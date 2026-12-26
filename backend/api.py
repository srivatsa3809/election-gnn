import math
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from train_gnn import ElectionGNN, build_hetero_data, fetch_graph_from_neo4j

WAVE_ORDER = [
    ("19:00", "7:00 PM ET"),
    ("19:30", "7:30 PM ET"),
    ("20:00", "8:00 PM ET"),
    ("20:30", "8:30 PM ET"),
    ("21:00", "9:00 PM ET"),
    ("22:00", "10:00 PM ET"),
    ("23:00", "11:00 PM ET"),
    ("00:00", "12:00 AM ET"),
    ("01:00", "1:00 AM ET"),
]
WAVE_LABELS = dict(WAVE_ORDER)

STATE: Dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    pols, dists, edges, donors = fetch_graph_from_neo4j()
    ckpt_path = Path(__file__).resolve().parent / "model.pt"
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    max_income = checkpoint.get("max_income", 100000.0)
    hidden_channels = checkpoint.get("hidden_channels", 64)

    data, _, _, _ = build_hetero_data(pols, dists, edges, max_income=max_income)
    model = ElectionGNN(data.metadata(), hidden_channels=hidden_channels)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.no_grad():
        z_dict = model.encode(data.x_dict, data.edge_index_dict)

    # Map donor slug -> {state_abbr: weight}
    donor_weights = {}
    for d in donors:
        donor_weights[d["slug"]] = {t["state_abbr"]: float(t["weight"]) for t in d["targets"]}

    STATE["model"] = model
    STATE["z_dict"] = z_dict
    STATE["pols"] = pols
    STATE["pol_idx_by_name"] = {p["name"]: i for i, p in enumerate(pols)}
    STATE["dists"] = dists
    STATE["donors"] = donors
    STATE["donor_weights"] = donor_weights
    print(f"API READY -> {len(dists)} states ({sum(d['ev'] for d in dists)} EVs), {len(pols)} candidates, {len(donors)} donors")
    yield
    STATE.clear()


app = FastAPI(title="Election Night in America API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SimulateRequest(BaseModel):
    dem_candidate: str
    rep_candidate: str
    dem_donors: Dict[str, float] = Field(default_factory=dict)
    rep_donors: Dict[str, float] = Field(default_factory=dict)
    national_env: float = Field(default=0.0, ge=-10.0, le=10.0)


def margin_rating(margin: float) -> str:
    abs_m = abs(margin)
    party = "D" if margin >= 0 else "R"
    if abs_m >= 12.0:
        return f"Safe {party}"
    if abs_m >= 6.0:
        return f"Likely {party}"
    if abs_m >= 2.0:
        return f"Lean {party}"
    return f"Tilt {party}"


@app.get("/api/health")
def health():
    dists = STATE.get("dists", [])
    return {
        "status": "ok",
        "states": len(dists),
        "total_ev": sum(d["ev"] for d in dists),
        "candidates": len(STATE.get("pols", [])),
        "donors": len(STATE.get("donors", [])),
    }


@app.get("/api/metadata")
def metadata():
    return {
        "candidates": [
            {
                "name": p["name"],
                "party": p["party"],
                "home_state": p["home_state"],
                "title": p["title"],
            }
            for p in STATE["pols"]
        ],
        "donors": [
            {
                "name": d["name"],
                "slug": d["slug"],
                "target_states": sorted(t["state_abbr"] for t in d["targets"]),
            }
            for d in STATE["donors"]
        ],
        "waves": [{"time": t, "label": lbl} for t, lbl in WAVE_ORDER],
    }


@app.post("/api/simulate")
def simulate(req: SimulateRequest):
    pol_idx_by_name = STATE["pol_idx_by_name"]
    if req.dem_candidate not in pol_idx_by_name or req.rep_candidate not in pol_idx_by_name:
        raise HTTPException(status_code=400, detail="Unknown candidate name.")

    dem_idx = pol_idx_by_name[req.dem_candidate]
    rep_idx = pol_idx_by_name[req.rep_candidate]
    dem_pol = STATE["pols"][dem_idx]
    rep_pol = STATE["pols"][rep_idx]

    dists = STATE["dists"]
    num_dists = len(dists)
    dist_indices = torch.arange(num_dists, dtype=torch.long)

    dem_edges = torch.stack([torch.full((num_dists,), dem_idx, dtype=torch.long), dist_indices])
    rep_edges = torch.stack([torch.full((num_dists,), rep_idx, dtype=torch.long), dist_indices])

    with torch.no_grad():
        dem_raw = STATE["model"].decode(STATE["z_dict"], dem_edges).tolist()
        rep_raw = STATE["model"].decode(STATE["z_dict"], rep_edges).tolist()

    donor_weights = STATE["donor_weights"]
    donor_names = {d["slug"]: d["name"] for d in STATE["donors"]}

    results: List[Dict] = []
    dem_ev = 0
    rep_ev = 0

    for i, d in enumerate(dists):
        abbr = d["state_abbr"]

        # Two-party baseline from trained GNN predictions
        raw_sum = max(dem_raw[i] + rep_raw[i], 1e-6)
        base_dem = (dem_raw[i] / raw_sum) * 98.5
        base_rep = (rep_raw[i] / raw_sum) * 98.5

        # Favorite-son home-state boost (+2.5 pts)
        home_shift = 0.0
        if dem_pol["home_state"] == abbr:
            home_shift += 2.5
        if rep_pol["home_state"] == abbr:
            home_shift -= 2.5

        # Multi-donor Neo4j INFLUENCES shift (diminishing returns via log1p)
        donor_shift = 0.0
        donor_breakdown = []
        for slug, state_map in donor_weights.items():
            dem_spend = max(float(req.dem_donors.get(slug, 50.0)), 0.0)
            rep_spend = max(float(req.rep_donors.get(slug, 50.0)), 0.0)
            net_log = math.log1p(dem_spend) - math.log1p(rep_spend)
            leverage = state_map.get(abbr, 0.25)
            impact = net_log * leverage * 0.65
            donor_shift += impact
            if abbr in state_map or abs(impact) >= 0.15:
                donor_breakdown.append({
                    "slug": slug,
                    "name": donor_names[slug],
                    "impact": round(impact, 2),
                    "targeted": abbr in state_map,
                })

        donor_breakdown.sort(key=lambda x: abs(x["impact"]), reverse=True)

        gnn_base_margin = base_dem - base_rep
        final_margin = gnn_base_margin + home_shift + donor_shift + req.national_env
        final_margin = max(min(final_margin, 88.0), -88.0)

        dem_pct = round(max(min(49.25 + final_margin / 2.0, 94.0), 4.0), 1)
        rep_pct = round(max(min(98.5 - dem_pct, 94.0), 4.0), 1)

        winner = "DEM" if final_margin >= 0 else "REP"
        if winner == "DEM":
            dem_ev += d["ev"]
        else:
            rep_ev += d["ev"]

        results.append({
            "state_abbr": abbr,
            "name": d["name"],
            "ev": d["ev"],
            "poll_close_et": d["poll_close_et"],
            "poll_close_label": WAVE_LABELS.get(d["poll_close_et"], d["poll_close_et"]),
            "median_income": d["median_income"],
            "dem_pct": dem_pct,
            "rep_pct": rep_pct,
            "margin": round(final_margin, 1),
            "gnn_base_margin": round(gnn_base_margin, 1),
            "home_shift": round(home_shift, 1),
            "donor_shift": round(donor_shift, 1),
            "winner": winner,
            "rating": margin_rating(final_margin),
            "is_battleground": abs(final_margin) < 6.0,
            "top_donors": donor_breakdown[:4],
        })

    overall_winner = "DEM" if dem_ev >= 270 else ("REP" if rep_ev >= 270 else "TIE")

    return {
        "dem_candidate": dem_pol,
        "rep_candidate": rep_pol,
        "dem_ev": dem_ev,
        "rep_ev": rep_ev,
        "total_ev": dem_ev + rep_ev,
        "winner": overall_winner,
        "waves": [{"time": t, "label": lbl} for t, lbl in WAVE_ORDER],
        "states": results,
    }