import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, global_mean_pool

class DistanceMPNNLayer(MessagePassing):
    def __init__(self, in_channels, out_channels):
        super().__init__(aggr='add')

        # message depends on node + distance
        self.message_mlp = nn.Sequential(
            nn.Linear(in_channels + 1, out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, out_channels)
        )

        self.update_mlp = nn.Sequential(
            nn.Linear(out_channels, out_channels),
            nn.ReLU()
        )

    def forward(self, x, edge_index, pos):
        row, col = edge_index

        # 🔥 compute distances
        dist = (pos[row] - pos[col]).norm(dim=1, keepdim=True)

        return self.propagate(edge_index, x=x, dist=dist)

    def message(self, x_j, dist):
        # concatenate neighbor features + distance
        return self.message_mlp(torch.cat([x_j, dist], dim=1))

    def update(self, aggr_out):
        return self.update_mlp(aggr_out)


class DistanceMPNN(nn.Module):
    def __init__(self, input_dim):
        super().__init__()

        self.conv1 = DistanceMPNNLayer(input_dim, 64)
        self.conv2 = DistanceMPNNLayer(64, 64)
        self.conv3 = DistanceMPNNLayer(64, 64)

        self.fc = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )

    def forward(self, x, edge_index, pos, batch):
        x = F.relu(self.conv1(x, edge_index, pos))
        x = F.relu(self.conv2(x, edge_index, pos))
        x = F.relu(self.conv3(x, edge_index, pos))

        x = global_mean_pool(x, batch)
        return self.fc(x)