import torch
import numpy as np
import pandas as pd
import os
import argparse
import time
import re
import random

from dqn_env_rich_state import RichDAGSchedulingEnv
from h_gfrl_agent import HGFRLAgent


# [NEW] Add Reproducibility
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_latest_model(model_dir, model_prefix):
    if not os.path.isdir(model_dir): return None, -1
    max_episode, latest_model_path = -1, None
    for filename in os.listdir(model_dir):
        if filename.startswith(model_prefix) and filename.endswith(".pth"):
            match = re.search(r'_ep_(\d+)\.pth$', filename)
            if match:
                episode = int(match.group(1))
                if episode > max_episode:
                    max_episode, latest_model_path = episode, os.path.join(model_dir, filename)
    return latest_model_path, max_episode


def main():
    set_seed(42) # [NEW] Call at start
    parser = argparse.ArgumentParser(description="Evaluate a trained H-GFRL PPO agent.")
    parser.add_argument("--model_path", type=str, default=None,
                        help="Full path to the model file. Overrides --episode.")
    parser.add_argument("--episode", type=int, default=None,
                        help="Episode number of the model to evaluate. If not set, the latest model will be used.")
    parser.add_argument("--task_file", type=str, default="eval_medium_normal_3x.csv",
                        help="Path to the task data CSV file for evaluation.")
    parser.add_argument("--output_dir", type=str, default="logs_h_gfrl_eval",
                        help="Directory to save the evaluation results.")
    args = parser.parse_args()

    # [FIXED] CRITICAL: The model directory and prefix MUST match the training script.
    model_dir = "logs_h_gfrl_ppo/saved_models"
    model_prefix = "h_gfrl_ppo_model"
    model_name = "H-GFRL-PPO"

    latest_episode = -1
    model_path = args.model_path

    if not model_path:
        if args.episode is not None:
            model_path = os.path.join(model_dir, f"{model_prefix}_ep_{args.episode}.pth")
        else:
            print("No model path or episode is specified, the latest model will be found automatically...")
            model_path, latest_episode = find_latest_model(model_dir, model_prefix)
            if latest_episode != -1:
                args.episode = latest_episode

    if not model_path or not os.path.exists(model_path):
        # [FIXED] The error message now correctly points to the new PPO model directory.
        raise FileNotFoundError(f"Unable to find the model to evaluate. Please check the path or ensure that the model exists in '{model_dir}'。")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 60)
    print(f"Start evaluating H-GFRL-PPO model: {os.path.basename(model_path)}")
    print(f"Using dataset: {args.task_file} | Device: {device}")
    print("=" * 60)

    vm_configs = ([{'type': 'large', 'cpu': 2, 'ram': 4, 'speed_coeff': 2.0 / 96.0}] * 10 +
                  [{'type': 'xlarge', 'cpu': 4, 'ram': 8, 'speed_coeff': 4.0 / 96.0}] * 10 +
                  [{'type': 'xlarge2', 'cpu': 8, 'ram': 16, 'speed_coeff': 8.0 / 96.0}] * 10 +
                  [{'type': 'xlarge4', 'cpu': 16, 'ram': 32, 'speed_coeff': 16.0 / 96.0}] * 10)

    # [MODIFIED] Ensure env config matches training config for correct input dimensions
    env = RichDAGSchedulingEnv(
        csv_file_path=args.task_file,
        vm_configs=vm_configs,
        reward_config={
            'alpha_time': 1e-4,
            'w_eft': 2.0,
            'fail_penalty': -50.0,  # Updated penalty matches training
            'use_rank_bonus': True  # Enable rank bonus for consistent reward logic
        },
        env_config={
            'enhanced_state': True  # CRITICAL: Must be True to match training state shape (9 features)
        }
    )

    _ = env.reset()
    while not env.action_required and not env._is_done():
        _, _, done, _ = env.process_events()
        if done:
            print("Error: the environment ended before finding any schedulable tasks.")
            return

    dummy_graph_state = env._get_graph_state()
    if dummy_graph_state is None:
        raise RuntimeError("Unable to get a valid initial graph state from the environment for configuring the agent。")

    local_node_feature_dim = dummy_graph_state['local_bipartite_graph']['node_features'].shape[1]
    active_node_feature_dim = dummy_graph_state['active_global_graph']['node_features'].shape[1]

    STATIC_EMBEDDING_DIM, GLOBAL_CONTEXT_DIM = 32, 64

    agent_config = {
        'env_params': {'num_vms': len(vm_configs)},
        'model_params': {
            'static_encoder': {'in_channels': 4, 'hidden_channels': 16, 'out_channels': STATIC_EMBEDDING_DIM},
            'global_encoder': {'in_channels': active_node_feature_dim + STATIC_EMBEDDING_DIM, 'hidden_channels': 128,
                               'out_channels': GLOBAL_CONTEXT_DIM, 'heads': 4},
            'actor': {'node_feature_dim': local_node_feature_dim, 'global_context_dim': GLOBAL_CONTEXT_DIM,
                      'hidden_dim': 64},
            'critic': {'global_context_dim': GLOBAL_CONTEXT_DIM, 'hidden_dim': 64}
        },
        'learning_params': {
            'lr': 0, 'gamma': 0, 'lambda': 0, 'clip_eps': 0,
            'k_epochs': 0, 'mini_batch_size': 0
        }
    }
    agent = HGFRLAgent(agent_config['env_params'], agent_config['model_params'], agent_config['learning_params'])

    checkpoint = torch.load(model_path, map_location=device)
    agent.static_encoder.load_state_dict(checkpoint['static_encoder'])
    agent.global_encoder.load_state_dict(checkpoint['global_encoder'])
    agent.actor.load_state_dict(checkpoint['actor'])
    agent.critic.load_state_dict(checkpoint['critic'])

    agent.static_encoder.eval()
    agent.global_encoder.eval()
    agent.actor.eval()
    agent.critic.eval()

    start_time_eval = time.time()
    done = False
    state = env._get_state()

    metrics_tracker = {
        'total_schedule_attempts': 0, 'total_schedule_failures': 0,
        'task_arrival_times': {task.task_id: task.start_time for task in env.tasks.values()},
        'task_first_schedule_attempt_times': {},
        'utilization_snapshots': {'cpu': [], 'ram': []},
        'load_imbalance_snapshots': {'cpu': [], 'ram': []}
    }

    while not done:
        if env.action_required:
            metrics_tracker['total_schedule_attempts'] += 1
            task_to_schedule = env.task_to_schedule
            if task_to_schedule and task_to_schedule.task_id not in metrics_tracker[
                'task_first_schedule_attempt_times']:
                metrics_tracker['task_first_schedule_attempt_times'][task_to_schedule.task_id] = env.current_time

            imbalance_cpu, imbalance_ram = env._calculate_weighted_imbalance()
            metrics_tracker['load_imbalance_snapshots']['cpu'].append(imbalance_cpu)
            metrics_tracker['load_imbalance_snapshots']['ram'].append(imbalance_ram)

            graph_state = env._get_graph_state()
            graph_state['local_bipartite_graph']['task_obj'] = env.task_to_schedule

            # [FIXED] Use the environment's authoritative mask method
            mask_np = env.get_valid_action_mask()
            action_mask = torch.tensor(mask_np, dtype=torch.float32, device=device)

            # Double check for safety
            if action_mask.sum() == 0:
                action_mask[:] = 1.0

            action, _, _ = agent.select_action(state, graph_state, action_mask)

            state, _, done, info = env.step(action)
            if not info.get('schedule_success', True):
                metrics_tracker['total_schedule_failures'] += 1

            total_used_cpu = sum(vm['cpu'] - vm['available_cpu'] for vm in env.vms)
            total_used_ram = sum(vm['ram'] - vm['available_ram'] for vm in env.vms)
            metrics_tracker['utilization_snapshots']['cpu'].append(
                total_used_cpu / env.total_cluster_cpu if env.total_cluster_cpu > 0 else 0)
            metrics_tracker['utilization_snapshots']['ram'].append(
                total_used_ram / env.total_cluster_ram if env.total_cluster_ram > 0 else 0)

        else:
            state, _, done, _ = env.process_events()

    flow_times = [env.task_completion_times[tid] - metrics_tracker['task_arrival_times'][tid] for tid in
                  env.completed_tasks if
                  tid in env.task_completion_times and tid in metrics_tracker['task_arrival_times']]
    wait_times = [metrics_tracker['task_first_schedule_attempt_times'][tid] - metrics_tracker['task_arrival_times'][tid]
                  for tid in env.completed_tasks if
                  tid in metrics_tracker['task_first_schedule_attempt_times'] and tid in metrics_tracker[
                      'task_arrival_times']]

    results = {
        'scheduler_name': f"{model_name}-ep{args.episode or 'latest'}",
        'makespan': env.current_time,
        'completion_rate': len(env.completed_tasks) / env.total_tasks if env.total_tasks > 0 else 0,
        'total_tasks': env.total_tasks, 'completed_tasks_count': len(env.completed_tasks),
        'failed_tasks_count': len(env.failed_tasks),
        'average_task_flow_time': float(np.mean(flow_times)) if flow_times else 0.0,
        'average_task_wait_time': float(np.mean(wait_times)) if wait_times else 0.0,
        'average_cluster_cpu_utilization': float(np.mean(metrics_tracker['utilization_snapshots']['cpu'])) if
        metrics_tracker['utilization_snapshots']['cpu'] else 0.0,
        'average_cluster_ram_utilization': float(np.mean(metrics_tracker['utilization_snapshots']['ram'])) if
        metrics_tracker['utilization_snapshots']['ram'] else 0.0,
        'average_cpu_load_imbalance': float(np.mean(metrics_tracker['load_imbalance_snapshots']['cpu'])) if
        metrics_tracker['load_imbalance_snapshots']['cpu'] else 0.0,
        'average_ram_load_imbalance': float(np.mean(metrics_tracker['load_imbalance_snapshots']['ram'])) if
        metrics_tracker['load_imbalance_snapshots']['ram'] else 0.0,
        'schedule_failure_rate': metrics_tracker['total_schedule_failures'] / metrics_tracker[
            'total_schedule_attempts'] if metrics_tracker['total_schedule_attempts'] > 0 else 0.0,
        'total_retry_count': env.total_retries
    }

    end_time_eval = time.time()
    print(
        f"Evaluation complete! Time consuming: {end_time_eval - start_time_eval:.2f}s | Makespan: {results['makespan']:.2f} | Completion: {results['completion_rate']:.4f}")

    os.makedirs(args.output_dir, exist_ok=True)
    output_filename = os.path.join(args.output_dir, "h-gfrl_ppo_evaluation_results.csv")
    results_df = pd.DataFrame([results])

    if os.path.exists(output_filename):
        results_df.to_csv(output_filename, mode='a', header=False, index=False)
    else:
        results_df.to_csv(output_filename, mode='w', header=True, index=False)
    print(f"Evaluation results saved to: {output_filename}")
    print("=" * 60)


if __name__ == "__main__":
    main()