import torch
import torch.nn as nn
import torch.nn.functional as F
# [REVERTED] Switch back to GATv2Conv for better dependency attention
from torch_geometric.nn import HypergraphConv, GATv2Conv, global_mean_pool


class StaticHypergraphEncoder(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = HypergraphConv(in_channels, hidden_channels)
        self.conv2 = HypergraphConv(hidden_channels, out_channels)
        self.relu = nn.ReLU()

    def forward(self, x, hyperedge_index):
        x = self.relu(self.conv1(x, hyperedge_index))
        x = self.conv2(x, hyperedge_index)
        return x


class GlobalDynamicStateEncoder(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, heads=4):
        super().__init__()
        # [REVERTED] Use GATv2 to capture task importance via attention mechanism
        self.conv1 = GATv2Conv(in_channels, hidden_channels, heads=heads, concat=True)
        # Output of conv1 is hidden_channels * heads
        self.conv2 = GATv2Conv(hidden_channels * heads, out_channels, heads=1, concat=False)
        self.relu = nn.ReLU()

    def forward(self, x, edge_index, batch, mask=None):
        x = self.relu(self.conv1(x, edge_index))
        x = self.conv2(x, edge_index)

        # [OPTIMIZATION] Masked Global Pooling
        # If mask is provided, use it to filter out completed tasks from the global context
        if mask is not None:
            # mask shape: (num_nodes, ) -> expand to (num_nodes, 1)
            mask_expanded = mask.unsqueeze(-1)

            # Zero out features of masked nodes
            x_masked = x * mask_expanded

            # Sum pooling with mask
            # Note: batch is all 0s in this setup, effectively summing everything
            # We implement manual global_mean_pool with mask

            # Sum features for graph 0 (batch=0)
            sum_x = torch.sum(x_masked, dim=0, keepdim=True)

            # Count active nodes
            active_count = torch.sum(mask_expanded, dim=0, keepdim=True)

            # Avoid division by zero
            global_context = sum_x / (active_count + 1e-8)
        else:
            global_context = global_mean_pool(x, batch)

        return global_context, x


class CAMNet(nn.Module):
    def __init__(self, node_feature_dim, global_context_dim, hidden_dim):
        super().__init__()
        # [REVERTED] Use GATv2 for local bipartite graph
        # heads=2, concat=True -> Output dim is hidden_dim * 2
        self.local_gnn = GATv2Conv(node_feature_dim, hidden_dim, heads=2, concat=True)

        # [OPTIMIZATION] Actor Input Enhancement
        # 1. VM Embeddings: hidden_dim * 2 (due to GAT heads)
        # 2. Global Context: global_context_dim
        # 3. Raw VM Features: node_feature_dim
        self.mlp_input_dim = (hidden_dim * 2) + global_context_dim + node_feature_dim

        self.mlp = nn.Sequential(
            nn.Linear(self.mlp_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        self.relu = nn.ReLU()

    def forward(self, local_graph_x, local_graph_edge_index, task_node_idx, global_context, action_mask=None):
        local_node_embeds = self.relu(self.local_gnn(local_graph_x, local_graph_edge_index))
        vm_embeds = local_node_embeds[task_node_idx + 1:]

        num_vms = vm_embeds.shape[0]
        expanded_global_context = global_context.expand(num_vms, -1)

        # [OPTIMIZATION] Extract Raw VM Features for skip-connection
        vm_original_features = local_graph_x[task_node_idx + 1:]

        fused_embeds = torch.cat([vm_embeds, expanded_global_context, vm_original_features], dim=1)

        logits = self.mlp(fused_embeds).squeeze(-1)

        if action_mask is not None:
            logits = logits + (action_mask - 1) * 1e9

        return logits


class GPVNet(nn.Module):
    def __init__(self, global_context_dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(global_context_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, global_context):
        return self.net(global_context)