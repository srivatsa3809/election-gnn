import os
from pathlib import Path
from dotenv import load_dotenv
from neo4j import GraphDatabase
import torch
import torch.nn as nn
from torch_geometric.data import HeteroData
from torch_geometric.nn import SAGEConv, to_hetero


def load_env():
    here = Path(__file__).resolve().parent
    for path in (here / ".env", here.parent / ".env"):
        if path.exists():
            load_dotenv(dotenv_path=path, override=True)
            return


class GNNEncoder(nn.Module):
    def __init__(self, hidden_channels: int):
        super().__init__()
        self.conv1 = SAGEConv((-1, -1), hidden_channels)
        self.conv2 = SAGEConv((-1, -1), hidden_channels)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index).relu()
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        return x


class ElectionGNN(nn.Module):
    def __init__(self, metadata, hidden_channels: int = 64):
        super().__init__()
        self.encoder = to_hetero(GNNEncoder(hidden_channels), metadata, aggr="sum")
        self.decoder = nn.Sequential(
            nn.Linear(hidden_channels * 2, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, 1),
        )

    def encode(self, x_dict, edge_index_dict):
        return self.encoder(x_dict, edge_index_dict)

    def decode(self, z_dict, edge_label_index):
        src = z_dict["politician"][edge_label_index[0]]
        dst = z_dict["district"][edge_label_index[1]]
        return torch.sigmoid(self.decoder(torch.cat([src, dst], dim=-1))).squeeze(-1)

    def forward(self, x_dict, edge_index_dict, edge_label_index):
        z_dict = self.encode(x_dict, edge_index_dict)
        return self.decode(z_dict, edge_label_index)


def fetch_graph_from_neo4j():
    load_env()
    uri = os.getenv("NEO4J_URI")
    user = os.getenv("NEO4J_USERNAME") or os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD")

    driver = GraphDatabase.driver(uri, auth=(user, password))
    with driver.session() as session:
        pols = session.run("""
            MATCH (p:Politician)
            RETURN elementId(p) AS id,
                   p.name AS name,
                   p.party AS party,
                   coalesce(p.home_state, '') AS home_state,
                   coalesce(p.title, '') AS title
            ORDER BY p.party, p.name
        """).data()

        dists = session.run("""
            MATCH (d:District)
            RETURN elementId(d) AS id,
                   d.state_abbr AS state_abbr,
                   d.name AS name,
                   d.ev AS ev,
                   d.poll_close_et AS poll_close_et,
                   coalesce(d.median_income, 70000.0) AS median_income,
                   coalesce(d.hist_dem_lean, 0.5) AS hist_dem_lean,
                   coalesce(d.hist_rep_lean, 0.5) AS hist_rep_lean
            ORDER BY d.state_abbr
        """).data()

        edges = session.run("""
            MATCH (p:Politician)-[r:RAN_IN]->(d:District)
            WHERE r.vote_share IS NOT NULL
            RETURN elementId(p) AS src,
                   elementId(d) AS dst,
                   r.vote_share AS vote_share
        """).data()

        donors = session.run("""
            MATCH (don:Donor)-[r:INFLUENCES]->(d:District)
            RETURN don.name AS name,
                   don.slug AS slug,
                   collect({state_abbr: d.state_abbr, weight: coalesce(r.weight, 1.5)}) AS targets
            ORDER BY don.name
        """).data()
    driver.close()
    return pols, dists, edges, donors


def build_hetero_data(pols, dists, edges, max_income=None):
    if max_income is None:
        max_income = max(d["median_income"] for d in dists) or 100000.0

    dist_by_abbr = {d["state_abbr"]: d for d in dists}
    pol_map = {p["id"]: i for i, p in enumerate(pols)}
    dist_map = {d["id"]: i for i, d in enumerate(dists)}

    pol_x = []
    for p in pols:
        party = (p["party"] or "").upper()
        home = dist_by_abbr.get(p["home_state"])
        home_dem = home["hist_dem_lean"] if home else 0.5
        home_inc = (home["median_income"] / max_income) if home else 0.7
        pol_x.append([
            1.0 if party == "DEM" else 0.0,
            1.0 if party == "REP" else 0.0,
            home_dem,
            home_inc,
        ])

    dist_x = [
        [d["median_income"] / max_income, d["hist_dem_lean"], d["hist_rep_lean"]]
        for d in dists
    ]

    src_idx, dst_idx, y_vals = [], [], []
    for e in edges:
        if e["src"] in pol_map and e["dst"] in dist_map:
            src_idx.append(pol_map[e["src"]])
            dst_idx.append(dist_map[e["dst"]])
            y_vals.append(float(e["vote_share"]))

    data = HeteroData()
    data["politician"].x = torch.tensor(pol_x, dtype=torch.float)
    data["district"].x = torch.tensor(dist_x, dtype=torch.float)
    edge_index = torch.tensor([src_idx, dst_idx], dtype=torch.long)
    data["politician", "ran_in", "district"].edge_index = edge_index
    data["district", "rev_ran_in", "politician"].edge_index = edge_index.flip(0)
    y = torch.tensor(y_vals, dtype=torch.float)

    return data, edge_index, y, max_income


def train():
    pols, dists, edges, _ = fetch_graph_from_neo4j()
    data, edge_index, y, max_income = build_hetero_data(pols, dists, edges)

    torch.manual_seed(42)
    perm = torch.randperm(y.size(0))
    split = int(0.8 * y.size(0))
    train_idx, val_idx = perm[:split], perm[split:]

    model = ElectionGNN(data.metadata(), hidden_channels=64)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    for epoch in range(1, 251):
        model.train()
        optimizer.zero_grad()
        preds = model(data.x_dict, data.edge_index_dict, edge_index[:, train_idx])
        loss = loss_fn(preds, y[train_idx])
        loss.backward()
        optimizer.step()

        if epoch == 1 or epoch % 50 == 0:
            model.eval()
            with torch.no_grad():
                val_preds = model(data.x_dict, data.edge_index_dict, edge_index[:, val_idx])
                val_mae = (val_preds - y[val_idx]).abs().mean().item() * 100.0
            print(f"Epoch {epoch:3d} | Train MSE: {loss.item():.4f} | Val MAE: {val_mae:.2f}% vote share")

    out_path = Path(__file__).resolve().parent / "model.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "max_income": max_income,
            "hidden_channels": 64,
        },
        out_path,
    )
    print(f"Saved trained model to {out_path}")


if __name__ == "__main__":
    train()