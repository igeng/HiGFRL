import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np
import itertools
from h_gfrl_models import (
    StaticHypergraphEncoder,
    GlobalDynamicStateEncoder,
    CAMNet,
    GPVNet
)


class HGFRLAgent:
    def __init__(self, env_params, model_params, learning_params):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.static_encoder = StaticHypergraphEncoder(**model_params['static_encoder']).to(self.device)
        self.global_encoder = GlobalDynamicStateEncoder(**model_params['global_encoder']).to(self.device)
        self.actor = CAMNet(**model_params['actor']).to(self.device)
        self.critic = GPVNet(**model_params['critic']).to(self.device)

        all_params = itertools.chain(
            self.static_encoder.parameters(), self.global_encoder.parameters(),
            self.actor.parameters(), self.critic.parameters()
        )
        self.optimizer = optim.Adam(all_params, lr=learning_params['lr'])

        self.gamma = learning_params['gamma']
        self.lam = learning_params['lambda']
        self.clip_eps = learning_params['clip_eps']
        self.k_epochs = learning_params['k_epochs']
        self.mini_batch_size = learning_params['mini_batch_size']
        self.entropy_coeff = 0.01
        self.env_params = env_params

    def _graph_state_to_torch(self, graph_state):
        if graph_state is None: return None
        torch_state = {}
        for graph_name, data in graph_state.items():
            torch_state[graph_name] = {
                k: torch.from_numpy(v).to(self.device) if isinstance(v, np.ndarray) else v
                for k, v in data.items() if k != 'task_obj'
            }
            if 'task_obj' in data:
                torch_state[graph_name]['task_obj'] = data['task_obj']
        return torch_state

    def _full_forward_pass(self, graph_state, action_mask=None):
        torch_state = self._graph_state_to_torch(graph_state)

        static_embedding = self.static_encoder(
            torch_state['static_hypergraph']['node_features'],
            torch_state['static_hypergraph']['hyperedge_index']
        )

        active_graph_data = torch_state['active_global_graph']
        # [MODIFIED] In optimized env, we have ALL tasks, not just active ones.
        # num_tasks here refers to total tasks in the job/env context
        num_total_tasks = active_graph_data['num_tasks']
        active_node_features = active_graph_data['node_features']

        # [NEW] Retrieve the batch mask for global pooling
        batch_mask = active_graph_data.get('batch_mask', None)

        static_embedding_dim = static_embedding.shape[1]
        static_embeds_tensor = torch.zeros(num_total_tasks, static_embedding_dim, device=self.device)

        for task_id, local_idx in graph_state['active_global_graph']['task_id_map'].items():
            if task_id in graph_state['static_hypergraph']['task_id_map']:
                static_idx = graph_state['static_hypergraph']['task_id_map'][task_id]
                static_embeds_tensor[local_idx] = static_embedding[static_idx]

        # Concatenate: Task Features (0..N) + Static Embeds
        fused_task_features = torch.cat([active_node_features[:num_total_tasks], static_embeds_tensor], dim=1)

        # VM Features (N..N+M)
        vm_features = active_node_features[num_total_tasks:]
        fused_vm_features = torch.cat(
            [vm_features, torch.zeros(vm_features.shape[0], static_embedding_dim, device=self.device)], dim=1)

        final_node_features = torch.cat([fused_task_features, fused_vm_features], dim=0)

        batch_vector = torch.zeros(final_node_features.shape[0], dtype=torch.long, device=self.device)

        # [MODIFIED] Pass batch_mask to encoder
        global_context, _ = self.global_encoder(final_node_features, active_graph_data['edge_index'], batch_vector,
                                                mask=batch_mask)

        local_graph = torch_state['local_bipartite_graph']
        logits = self.actor(local_graph['node_features'], local_graph['edge_index'], local_graph['task_node_idx'],
                            global_context, action_mask)
        value = self.critic(global_context)

        dist = Categorical(logits=logits)
        return dist, value, logits

    def select_action(self, state, graph_state, action_mask):
        self.static_encoder.eval()
        self.global_encoder.eval()
        self.actor.eval()
        self.critic.eval()
        with torch.no_grad():
            dist, value, _ = self._full_forward_pass(graph_state, action_mask)
            action = dist.sample()
            log_prob = dist.log_prob(action)
        return action.item(), log_prob.item(), value.item()

    def update(self, buffer):
        # [Safety Check] Skip update if buffer is too small
        if len(buffer) < self.mini_batch_size:
            return None

        self.static_encoder.train()
        self.global_encoder.train()
        self.actor.train()
        self.critic.train()

        states, graph_states, actions, rewards, dones, old_log_probs, old_values, action_masks = zip(*buffer)

        rewards = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        dones = torch.tensor(dones, dtype=torch.float32, device=self.device)
        actions = torch.tensor(actions, dtype=torch.int64, device=self.device)
        old_log_probs = torch.tensor(old_log_probs, dtype=torch.float32, device=self.device)
        old_values = torch.tensor(old_values, dtype=torch.float32, device=self.device).squeeze()
        action_masks = torch.stack(action_masks).to(self.device)

        with torch.no_grad():
            _, next_value, _ = self._full_forward_pass(graph_states[-1], action_masks[-1])
            next_value = next_value.squeeze()

        advantages = torch.zeros_like(rewards, device=self.device)
        last_gae_lam = 0
        for t in reversed(range(len(rewards))):
            next_val = old_values[t + 1] if t < len(rewards) - 1 else next_value
            next_non_terminal = 1.0 - dones[t]
            delta = rewards[t] + self.gamma * next_val * next_non_terminal - old_values[t]
            advantages[t] = last_gae_lam = delta + self.gamma * self.lam * next_non_terminal * last_gae_lam

        returns = advantages + old_values

        # [OPTIMIZATION] Normalize advantages for stability
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        total_loss = 0
        num_samples = len(states)
        # Iterate over full batches
        for _ in range(self.k_epochs):
            indices = np.arange(num_samples)
            np.random.shuffle(indices)
            for start in range(0, num_samples - self.mini_batch_size + 1, self.mini_batch_size):
                end = start + self.mini_batch_size
                batch_indices = indices[start:end]

                batch_graph_states = [graph_states[i] for i in batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                batch_action_masks = action_masks[batch_indices]

                log_probs_new, state_values, dist_entropies = [], [], []
                for i, g_state in enumerate(batch_graph_states):
                    dist, value, _ = self._full_forward_pass(g_state, batch_action_masks[i])
                    log_probs_new.append(dist.log_prob(batch_actions[i]))
                    state_values.append(value)
                    dist_entropies.append(dist.entropy())

                log_probs_new = torch.stack(log_probs_new)
                state_values = torch.cat(state_values).squeeze()
                dist_entropies = torch.stack(dist_entropies).mean()

                ratios = torch.exp(log_probs_new - batch_old_log_probs)

                surr1 = ratios * batch_advantages
                surr2 = torch.clamp(ratios, 1 - self.clip_eps, 1 + self.clip_eps) * batch_advantages
                actor_loss = -torch.min(surr1, surr2).mean()

                critic_loss = F.mse_loss(state_values, batch_returns)
                loss = actor_loss + 0.5 * critic_loss - self.entropy_coeff * dist_entropies

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()

        # Avoid division by zero
        steps = max(1, (num_samples // self.mini_batch_size) * self.k_epochs)
        return total_loss / steps

    def get_model_state(self):
        return {
            'static_encoder': self.static_encoder.state_dict(),
            'global_encoder': self.global_encoder.state_dict(),
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
        }