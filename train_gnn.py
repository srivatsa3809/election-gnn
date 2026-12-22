import torch
import torch.nn.functional as F
import torch_geometric.transforms as T
from torch_geometric.data import HeteroData
from torch_geometric.nn import SAGEConv, to_hetero

# For reproducible random numbers every time you run this
torch.manual_seed(42)

# ==========================================
# 1. BUILD THE MINI GRAPH (HeteroData)
# ==========================================
data = HeteroData()

# Node feature tables (placeholders — we'll swap in Neo4j data next!)
data['politician'].x = torch.randn(53, 3)   # e.g., [money_raised, is_dem, is_incumbent]
data['district'].x   = torch.randn(50, 2)   # e.g., [median_income, population]
data['donor'].x      = torch.randn(4, 1)    # e.g., [total_donated]

# Target labels: fake vote_share between 0.0 and 1.0 (shape: [53, 1])
data['politician'].y = torch.rand(53, 1)

# Edges: row 0 = source node index, row 1 = destination node index
data['politician', 'ran_in', 'district'].edge_index = torch.stack([
    torch.arange(53),                       # politician 0..52
    torch.randint(0, 50, (53,))             # connected to district 0..49
])

data['donor', 'funded', 'politician'].edge_index = torch.tensor([
    [0, 0, 1, 2, 3],                        # 4 donors -> 5 FUNDED edges
    [1, 4, 12, 27, 40]                      # politician indices
], dtype=torch.long)

# Make edges two-way so messages flow back AND forth between nodes
data = T.ToUndirected()(data)

# ==========================================
# 2. CREATE A 70 / 30 TRAIN-TEST SPLIT
# ==========================================
num_pols = data['politician'].x.size(0)     # 53
perm = torch.randperm(num_pols)             # Shuffle indices 0..52
split = int(0.7 * num_pols)                 # 37 train, 16 test

train_mask = torch.zeros(num_pols, dtype=torch.bool)
test_mask  = torch.zeros(num_pols, dtype=torch.bool)
train_mask[perm[:split]] = True
test_mask[perm[split:]]  = True

data['politician'].train_mask = train_mask
data['politician'].test_mask  = test_mask

# ==========================================
# 3. DEFINE THE 2-LAYER GNN MODEL
# ==========================================
class GNN(torch.nn.Module):
    def __init__(self, hidden_channels, out_channels):
        super().__init__()
        # (-1, -1) lets PyG auto-detect each node type's column count
        self.conv1 = SAGEConv((-1, -1), hidden_channels)
        self.conv2 = SAGEConv((-1, -1), out_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index).relu()  # Layer 1: weighted sum + ReLU
        x = self.conv2(x, edge_index)         # Layer 2: final vote_share guess
        return x

model = GNN(hidden_channels=8, out_channels=1)
# Convert the single GNN blueprint to handle all node & edge types
model = to_hetero(model, data.metadata(), aggr='sum')

# ==========================================
# 4. OPTIMIZER & TRAINING LOOP
# ==========================================
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

for epoch in range(1, 101):
    # --- TRAINING ---
    model.train()
    optimizer.zero_grad()

    out = model(data.x_dict, data.edge_index_dict)['politician']  # All 53 guesses

    # Only compute loss on the 37 TRAINING politicians
    train_loss = F.mse_loss(out[train_mask], data['politician'].y[train_mask])
    train_loss.backward()   # Calculate gradients
    optimizer.step()        # Update weights

    # --- TESTING (No weight updates!) ---
    if epoch % 10 == 0:
        model.eval()
        with torch.no_grad():
            preds = model(data.x_dict, data.edge_index_dict)['politician']
            test_loss = F.mse_loss(preds[test_mask], data['politician'].y[test_mask])
        print(f"Epoch {epoch:3d} | Train Loss: {train_loss.item():.4f} | Test Loss: {test_loss.item():.4f}")