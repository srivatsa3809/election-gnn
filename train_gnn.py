import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import SAGEConv, to_hetero
from neo4j import GraphDatabase
from pathlib import Path
from dotenv import load_dotenv

env_path = Path(__file__).resolve().parent / ".env"
loaded = load_dotenv(dotenv_path=env_path, override=True)

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USERNAME") or os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

print(f"DEBUG -> .env found: {loaded} | URI: {NEO4J_URI} | USER: {NEO4J_USER} | PW_SET: {NEO4J_PASSWORD != 'password'}")
# 1. Load Graph from Neo4j
def load_graph_from_neo4j():
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    with driver.session() as session:
        pols = session.run("""
            MATCH (p:Politician)
            RETURN elementId(p) AS id, p.party AS party, p.office AS office
        """).data()

        dists = session.run("""
            MATCH (d:District)
            RETURN elementId(d) AS id,
                   coalesce(d.median_income, 70000.0) AS income,
                   coalesce(d.hist_dem_lean, 0.5) AS dem_lean,
                   coalesce(d.hist_rep_lean, 0.5) AS rep_lean
        """).data()

        edges = session.run("""
            MATCH (p:Politician)-[r:RAN_IN]->(d:District)
            WHERE r.vote_share IS NOT NULL
            RETURN elementId(p) AS src,
                   elementId(d) AS dst,
                   coalesce(r.receipts, 0.0) AS receipts,
                   coalesce(r.total_spent, 0.0) AS spent,
                   r.vote_share AS vote_share
        """).data()
    driver.close()

    pol_map = {row["id"]: i for i, row in enumerate(pols)}
    dist_map = {row["id"]: i for i, row in enumerate(dists)}

    # Politician features (4): [is_dem, is_rep, is_senate, is_pres]
    pol_x = []
    for p in pols:
        party = (p["party"] or "").upper()
        office = (p["office"] or "Senate").lower()
        pol_x.append([
            1.0 if party in ("DEM", "DEMOCRAT") else 0.0,
            1.0 if party in ("REP", "REPUBLICAN") else 0.0,
            1.0 if office == "senate" else 0.0,
            1.0 if office == "president" else 0.0,
        ])

    # District features (3): [norm_income, hist_dem_lean, hist_rep_lean]
    max_income = max((d["income"] for d in dists), default=100000.0) or 100000.0
    dist_x = [
        [d["income"] / max_income, d["dem_lean"], d["rep_lean"]]
        for d in dists
    ]

    # Edges + Money features (2): [log1p(receipts), log1p(spent)]
    src_idx, dst_idx, edge_money, y = [], [], [], []
    for e in edges:
        if e["src"] in pol_map and e["dst"] in dist_map:
            src_idx.append(pol_map[e["src"]])
            dst_idx.append(dist_map[e["dst"]])
            edge_money.append([
                math.log1p(max(0.0, float(e["receipts"]))) / 25.0,
                math.log1p(max(0.0, float(e["spent"]))) / 25.0,
            ])
            y.append(float(e["vote_share"]))

    data = HeteroData()
    data["politician"].x = torch.tensor(pol_x, dtype=torch.float)
    data["district"].x = torch.tensor(dist_x, dtype=torch.float)

    edge_index = torch.tensor([src_idx, dst_idx], dtype=torch.long)
    data["politician", "ran_in", "district"].edge_index = edge_index
    data["politician", "ran_in", "district"].edge_attr = torch.tensor(edge_money, dtype=torch.float)
    data["politician", "ran_in", "district"].y = torch.tensor(y, dtype=torch.float)

    # Reverse edges so message passing flows both ways
    data["district", "rev_ran_in", "politician"].edge_index = edge_index.flip(0)

    return data, max_income


# 2. Define the 2-Layer GraphSAGE Encoder + 130->32->1 Sigmoid Decoder
class GNNEncoder(nn.Module):
    def __init__(self, hidden_channels=64):
        super().__init__()
        self.conv1 = SAGEConv((-1, -1), hidden_channels)
        self.conv2 = SAGEConv((-1, -1), hidden_channels)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.2, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        return x


class ElectionGNN(nn.Module):
    def __init__(self, metadata, hidden_channels=64):
        super().__init__()
        self.encoder = to_hetero(GNNEncoder(hidden_channels), metadata, aggr="sum")
        # 64 (politician) + 64 (district) + 2 (money) = 130
        self.decoder = nn.Sequential(
            nn.Linear(hidden_channels * 2 + 2, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x_dict, edge_index_dict, edge_label_index, edge_money):
        z_dict = self.encoder(x_dict, edge_index_dict)
        pol_emb = z_dict["politician"][edge_label_index[0]]
        dist_emb = z_dict["district"][edge_label_index[1]]
        combined = torch.cat([pol_emb, dist_emb, edge_money], dim=-1)
        return self.decoder(combined).squeeze(-1)


# 3. Train & Save
def train():
    data, max_income = load_graph_from_neo4j()
    edge_index = data["politician", "ran_in", "district"].edge_index
    edge_money = data["politician", "ran_in", "district"].edge_attr
    y = data["politician", "ran_in", "district"].y

    # 80/20 Train/Val split
    num_edges = y.size(0)
    perm = torch.randperm(num_edges)
    split = int(0.8 * num_edges)
    train_idx, val_idx = perm[:split], perm[split:]

    model = ElectionGNN(data.metadata(), hidden_channels=64)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    for epoch in range(1, 201):
        model.train()
        optimizer.zero_grad()
        preds = model(data.x_dict, data.edge_index_dict, edge_index[:, train_idx], edge_money[train_idx])
        loss = loss_fn(preds, y[train_idx])
        loss.backward()
        optimizer.step()

        if epoch % 25 == 0 or epoch == 1:
            model.eval()
            with torch.no_grad():
                val_preds = model(data.x_dict, data.edge_index_dict, edge_index[:, val_idx], edge_money[val_idx])
                val_mae = torch.mean(torch.abs(val_preds - y[val_idx])).item() * 100
            print(f"Epoch {epoch:3d} | Train MSE: {loss.item():.4f} | Val MAE: {val_mae:.2f}% vote share")

    torch.save({
        "model_state_dict": model.state_dict(),
        "max_income": max_income,
    }, "model.pt")
    print("Saved trained model to model.pt")


if __name__ == "__main__":
    train()