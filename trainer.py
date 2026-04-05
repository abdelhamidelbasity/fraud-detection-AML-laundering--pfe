"""
GNN Fraud Detection - Node Classification
"""

import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
import numpy as np


# -------------------------------
# 1️⃣ LOAD DATA
# -------------------------------
df = pd.read_csv("final_edge_dataset.csv")

ID_COLS   = ['from_node','to_node','from_account','to_account','from_bank','to_bank']
LABEL_COL = 'label'

feature_cols = [c for c in df.columns if c not in ID_COLS + [LABEL_COL]]

# Build node mapping
nodes = pd.unique(df[['from_node','to_node']].values.ravel())
node_map = {node:i for i,node in enumerate(nodes)}

# Create edge index
edges = []
for _, row in df.iterrows():
    edges.append([node_map[row['from_node']], node_map[row['to_node']]])

edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()

# Node features (aggregation simple)
node_features = np.zeros((len(nodes), len(feature_cols)))

for _, row in df.iterrows():
    idx = node_map[row['from_node']]
    node_features[idx] += row[feature_cols].values

scaler = StandardScaler()
node_features = scaler.fit_transform(node_features)

x = torch.tensor(node_features, dtype=torch.float)

# Node labels (if node ever fraud)
labels = np.zeros(len(nodes))

for _, row in df.iterrows():
    if row[LABEL_COL] == 1:
        labels[node_map[row['from_node']]] = 1

y = torch.tensor(labels, dtype=torch.long)

data = Data(x=x, edge_index=edge_index, y=y)


# -------------------------------
# 2️⃣ TRAIN / TEST SPLIT
# -------------------------------
indices = np.arange(len(nodes))
train_idx, test_idx = train_test_split(indices, test_size=0.2, stratify=labels)

train_mask = torch.zeros(len(nodes), dtype=torch.bool)
test_mask  = torch.zeros(len(nodes), dtype=torch.bool)

train_mask[train_idx] = True
test_mask[test_idx]   = True

data.train_mask = train_mask
data.test_mask  = test_mask


# -------------------------------
# 3️⃣ MODEL
# -------------------------------
class GCN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = GCNConv(x.shape[1], 128)
        self.conv2 = GCNConv(128, 64)
        self.conv3 = GCNConv(64, 2)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = self.conv3(x, edge_index)
        return F.log_softmax(x, dim=1)


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = GCN().to(device)
data = data.to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=5e-4)


# -------------------------------
# 4️⃣ TRAINING
# -------------------------------
for epoch in range(201):
    model.train()
    optimizer.zero_grad()
    out = model(data)
    loss = F.nll_loss(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()

    if epoch % 20 == 0:
        print(f"Epoch {epoch} | Loss: {loss.item():.4f}")


# -------------------------------
# 5️⃣ EVALUATION
# -------------------------------
model.eval()
pred = model(data).argmax(dim=1)

y_true = data.y[data.test_mask].cpu()
y_pred = pred[data.test_mask].cpu()

print("\nClassification Report:")
print(classification_report(y_true, y_pred))