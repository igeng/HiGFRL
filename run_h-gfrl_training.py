import torch
import numpy as np
import csv
import random
from datetime import datetime
import os
import torch.optim as optim

from h_gfrl_agent import HGFRLAgent
from dqn_env_rich_state import RichDAGSchedulingEnv

# [NEW] Add Reproducibility
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# --- 主训练脚本 ---
if __name__ == "__main__":
    set_seed(42) # [NEW] Call at start

    # --- 1. Parameters and Init ---
    TOTAL_EPISODES = 200
    STEP_LOG_INTERVAL = 500

    # [OPTIMIZED] Hyperparameters
    UPDATE_TIMESTEP = 2048
    MINI_BATCH_SIZE = 128
    EPOCHS_PER_UPDATE = 4

    GAMMA = 0.99
    LAMBDA = 0.95
    CLIP_EPS = 0.2

    # [TUNING] Increase initial entropy to encourage exploration away from "safe but slow" policies
    ENTROPY_COEFF_START = 0.05
    ENTROPY_COEFF_END = 0.001
    ENTROPY_DECAY_EPISODES = int(TOTAL_EPISODES * 0.9) # Decay slower

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vm_configs = ([{'type': 'large', 'cpu': 2, 'ram': 4, 'speed_coeff': 2.0 / 96.0}] * 10 +
                  [{'type': 'xlarge', 'cpu': 4, 'ram': 8, 'speed_coeff': 4.0 / 96.0}] * 10 +
                  [{'type': 'xlarge2', 'cpu': 8, 'ram': 16, 'speed_coeff': 8.0 / 96.0}] * 10 +
                  [{'type': 'xlarge4', 'cpu': 16, 'ram': 32, 'speed_coeff': 16.0 / 96.0}] * 10)

    env_config = {
        'csv_file_path': 'train_main.csv',
        'vm_configs': vm_configs,
        'reward_config': {
            'alpha_time': 1e-4,
            'w_eft': 2.0,
            'fail_penalty': -50.0,
            'use_rank_bonus': True
        },
        'env_config': {
            'enhanced_state': True
        }
    }

    train_env = RichDAGSchedulingEnv(**env_config)

    # Initialize agent
    dummy_state = train_env.reset()
    dummy_graph_state = train_env._get_graph_state()
    if dummy_graph_state:
        local_node_feature_dim = dummy_graph_state['local_bipartite_graph']['node_features'].shape[1]
        active_node_feature_dim = dummy_graph_state['active_global_graph']['node_features'].shape[1]
    else:
        local_node_feature_dim = 21
        active_node_feature_dim = 19

    STATIC_EMBEDDING_DIM = 32
    GLOBAL_CONTEXT_DIM = 64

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
            'lr': 0.0001, # [TUNING] Lower LR for stability with GAT
            'gamma': GAMMA, 'lambda': LAMBDA, 'clip_eps': CLIP_EPS,
            'k_epochs': EPOCHS_PER_UPDATE, 'mini_batch_size': MINI_BATCH_SIZE
        }
    }

    agent = HGFRLAgent(agent_config['env_params'], agent_config['model_params'], agent_config['learning_params'])

    scheduler = optim.lr_scheduler.LinearLR(agent.optimizer, start_factor=1.0, end_factor=0.1, total_iters=TOTAL_EPISODES)

    buffer = []

    log_dir = "logs_h_gfrl_ppo"
    model_save_dir = os.path.join(log_dir, "saved_models")
    os.makedirs(model_save_dir, exist_ok=True)

    current_time_str = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filename = os.path.join(log_dir, f"h_gfrl_ppo_training_log_{current_time_str}.csv")

    print("=" * 60)
    print("Start H-GFRL PPO Agent Training ...")
    print("=" * 60)

    with open(log_filename, 'w', newline='') as csvfile:
        header = ['episode', 'cumulative_reward', 'average_loss']
        csv_writer = csv.writer(csvfile)
        csv_writer.writerow(header)

        decision_step = 0

        for episode in range(1, TOTAL_EPISODES + 1):
            decay_progress = min(1.0, (episode - 1) / ENTROPY_DECAY_EPISODES)
            agent.entropy_coeff = ENTROPY_COEFF_START - (ENTROPY_COEFF_START - ENTROPY_COEFF_END) * decay_progress

            state = train_env.reset()

            cumulative_reward = 0.0
            episode_losses = []
            episode_steps = 0

            done = False
            while not done:
                if train_env.action_required:
                    graph_state = train_env._get_graph_state()
                    if graph_state is None:
                        _, _, done, _ = train_env.process_events()
                        continue
                    graph_state['local_bipartite_graph']['task_obj'] = train_env.task_to_schedule

                    mask_np = train_env.get_valid_action_mask()
                    action_mask = torch.tensor(mask_np, dtype=torch.float32, device=device)

                    if action_mask.sum() == 0:
                        action_mask[:] = 1.0

                    action, log_prob, value = agent.select_action(state, graph_state, action_mask)

                    next_state, reward, done, info = train_env.step(action)

                    # [CRITICAL TUNING] Reward Scaling
                    scaled_reward = reward / 100.0

                    cumulative_reward += reward # Log raw reward for readability

                    # Store SCALED reward in buffer
                    buffer.append((state, graph_state, action, scaled_reward, done, log_prob, value, action_mask))

                    state = next_state
                    decision_step += 1
                    episode_steps += 1

                    if len(buffer) >= UPDATE_TIMESTEP:
                        loss = agent.update(buffer)
                        if loss is not None:
                            episode_losses.append(loss)
                        buffer.clear()

                    if episode_steps % STEP_LOG_INTERVAL == 0:
                        print(f"  ... Episode {episode}, Step {episode_steps}, Info: {info.get('msg', 'Processing')}")

                else:
                    state, _, done, _ = train_env.process_events()

            if len(buffer) > 0:
                loss = agent.update(buffer)
                if loss is not None:
                    episode_losses.append(loss)
                buffer.clear()

            scheduler.step()

            avg_loss = np.mean(episode_losses) if episode_losses else 0.0
            print(f"Episode {episode}/{TOTAL_EPISODES} | CumReward: {cumulative_reward:.2f} | Avg Loss: {avg_loss:.4f}")
            csv_writer.writerow([episode, cumulative_reward, avg_loss])
            csvfile.flush()

            torch.save(agent.get_model_state(), os.path.join(model_save_dir, f"h_gfrl_ppo_model_ep_{episode}.pth"))

    print("=" * 60)
    print("训练完成！")
    print("=" * 60)