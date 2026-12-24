import os
import math
import torch
import pandas as pd
import plotly.express as px
import streamlit as st
from neo4j import GraphDatabase
from dotenv import load_dotenv
from train_gnn import ElectionGNN

load_dotenv()

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

# Standard 2024/2028 Electoral College Votes by State
EV_MAP = {
    "AL": 9, "AK": 3, "AZ": 11, "AR": 6, "CA": 54, "CO": 10, "CT": 7, "DE": 3,
    "DC": 3, "FL": 30, "GA": 16, "HI": 4, "ID": 4, "IL": 19, "IN": 11, "IA": 6,
    "KS": 6, "KY": 8, "LA": 8, "ME": 4, "MD": 10, "MA": 11, "MI": 15, "MN": 10,
    "MS": 6, "MO": 10, "MT": 4, "NE": 5, "NV": 6, "NH": 4, "NJ": 14, "NM": 5,
    "NY": 28, "NC": 16, "ND": 3, "OH": 17, "OK": 7, "OR": 8, "PA": 19, "RI": 4,
    "SC": 9, "SD": 3, "TN": 11, "TX": 40, "UT": 6, "VT": 3, "VA": 13, "WA": 12,
    "WV": 4, "WI": 10, "WY": 3,
}

FUNDRAISING_PRESETS = {
    "Grassroots Outsider ($150M)": 150_000_000.0,
    "Standard Major Nominee ($500M)": 500_000_000.0,
    "Mega-Fundraiser ($1.0B)": 1_000_000_000.0,
}

st.set_page_config(page_title="Election Night GNN", layout="wide")


@st.cache_resource
@st.cache_resource
def load_assets():
    """Load Neo4j graph, metadata, and trained GNN weights once."""
    from pathlib import Path
    from dotenv import load_dotenv
    from torch_geometric.data import HeteroData

    env_path = Path(__file__).resolve().parent / ".env"
    load_dotenv(dotenv_path=env_path, override=True)

    uri = os.getenv("NEO4J_URI")
    user = os.getenv("NEO4J_USERNAME") or os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD")

    driver = GraphDatabase.driver(uri, auth=(user, password))
    with driver.session() as session:
        pols = session.run("""
            MATCH (p:Politician)
            OPTIONAL MATCH (p)-[r:RAN_IN]->(:District)
            RETURN elementId(p) AS id,
                   coalesce(p.name, 'Unknown') AS name,
                   coalesce(p.party, '') AS party,
                   coalesce(p.office, 'Senate') AS office,
                   avg(coalesce(r.receipts, 0.0)) AS avg_receipts,
                   avg(coalesce(r.total_spent, 0.0)) AS avg_spent
        """).data()

        dists = session.run("""
            MATCH (d:District)
            RETURN elementId(d) AS id,
                   coalesce(d.state_abbr, d.state, d.name, '') AS state,
                   coalesce(d.median_income, 70000.0) AS income,
                   coalesce(d.hist_dem_lean, 0.5) AS dem_lean,
                   coalesce(d.hist_rep_lean, 0.5) AS rep_lean
        """).data()

        edges = session.run("""
            MATCH (p:Politician)-[r:RAN_IN]->(d:District)
            WHERE r.vote_share IS NOT NULL
            RETURN elementId(p) AS src,
                   elementId(d) AS dst,
                   p.name AS pol_name,
                   p.party AS party,
                   coalesce(p.office, 'Senate') AS office,
                   coalesce(d.state_abbr, d.state, d.name, '') AS state,
                   coalesce(r.year, 0) AS year,
                   coalesce(r.receipts, 0.0) AS receipts,
                   coalesce(r.total_spent, 0.0) AS spent,
                   r.vote_share AS vote_share
        """).data()
    driver.close()

    checkpoint = torch.load("model.pt", map_location="cpu", weights_only=False)
    max_income = checkpoint.get("max_income", 100000.0)

    pol_map = {row["id"]: i for i, row in enumerate(pols)}
    dist_map = {row["id"]: i for i, row in enumerate(dists)}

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

    dist_x = [
        [d["income"] / max_income, d["dem_lean"], d["rep_lean"]]
        for d in dists
    ]

    src_idx, dst_idx = [], []
    for e in edges:
        if e["src"] in pol_map and e["dst"] in dist_map:
            src_idx.append(pol_map[e["src"]])
            dst_idx.append(dist_map[e["dst"]])

    data = HeteroData()
    data["politician"].x = torch.tensor(pol_x, dtype=torch.float)
    data["district"].x = torch.tensor(dist_x, dtype=torch.float)
    edge_index = torch.tensor([src_idx, dst_idx], dtype=torch.long)
    data["politician", "ran_in", "district"].edge_index = edge_index
    data["district", "rev_ran_in", "politician"].edge_index = edge_index.flip(0)

    model = ElectionGNN(data.metadata(), hidden_channels=64)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, data, pols, dists, pd.DataFrame(edges) 

def predict_candidate(model, data, pol_idx, party_flag, dist_indices, total_money):
    """Run GNN inference for either a known politician or a brand-new custom candidate."""
    x_dict = {k: v.clone() for k, v in data.x_dict.items()}
    edge_index_dict = {k: v.clone() for k, v in data.edge_index_dict.items()}

    if pol_idx is None:
        # Inductive inference: append a new presidential candidate node
        new_feat = torch.tensor(
            [[1.0 if party_flag == "DEM" else 0.0, 1.0 if party_flag == "REP" else 0.0, 0.0, 1.0]],
            dtype=torch.float,
        )
        pol_idx = x_dict["politician"].size(0)
        x_dict["politician"] = torch.cat([x_dict["politician"], new_feat], dim=0)

    num_states = len(dist_indices)
    edge_label_index = torch.tensor(
        [[pol_idx] * num_states, dist_indices], dtype=torch.long
    )

    # Spread national campaign money proportionally across states (approx. per-state log scale)
    per_state_money = max(0.0, total_money / max(num_states, 1))
    log_money = math.log1p(per_state_money) / 25.0
    edge_money = torch.tensor([[log_money, log_money]] * num_states, dtype=torch.float)

    with torch.no_grad():
        preds = model(x_dict, edge_index_dict, edge_label_index, edge_money)
    return preds.numpy()


# --- Main App ---
st.title("Election Night in America — GNN Forecaster")

model, data, pols, dists, edges_df = load_assets()

# Filter districts to valid 2-letter US states in EV_MAP
state_rows = [(i, d) for i, d in enumerate(dists) if str(d["state"]).upper() in EV_MAP]
seen_states = {}
for idx, d in state_rows:
    st_code = str(d["state"]).upper()
    if st_code not in seen_states:
        seen_states[st_code] = idx

state_codes = sorted(seen_states.keys())
state_indices = [seen_states[s] for s in state_codes]

tab1, tab2 = st.tabs(["2028 Presidential Simulator", "Senate Data Explorer"])

# ======================== TAB 1: 2028 SIMULATOR ========================
with tab1:
    st.subheader("Configure 2028 Matchup & Campaign Finance")

    dem_pols = [p for p in pols if (p["party"] or "").upper() in ("DEM", "DEMOCRAT")]
    rep_pols = [p for p in pols if (p["party"] or "").upper() in ("REP", "REPUBLICAN")]

    col_d, col_r = st.columns(2)

    with col_d:
        st.markdown("### Democratic Candidate")
        dem_options = ["Custom Candidate..."] + sorted({p["name"] for p in dem_pols})
        dem_choice = st.selectbox("Select Democrat", dem_options, index=min(1, len(dem_options) - 1))

        if dem_choice == "Custom Candidate...":
            dem_name = st.text_input("Custom Dem Name", value="Alex Rivera (D)")
            dem_preset = st.selectbox("Dem Fundraising Tier", list(FUNDRAISING_PRESETS.keys()), index=1)
            dem_base_money = FUNDRAISING_PRESETS[dem_preset]
            dem_idx = None
        else:
            dem_name = dem_choice
            dem_record = next(p for p in dem_pols if p["name"] == dem_choice)
            dem_idx = pols.index(dem_record)
            dem_base_money = max(dem_record["avg_receipts"] or 0.0, 500_000_000.0)
            st.caption(f"FEC Baseline: **${dem_base_money / 1e6:,.1f}M**")

        dem_shift = st.slider("Dem Fundraising What-If (%)", -50, 50, 0, step=5, key="dem_slider")
        dem_money = dem_base_money * (1 + dem_shift / 100.0)

    with col_r:
        st.markdown("### Republican Candidate")
        rep_options = ["Custom Candidate..."] + sorted({p["name"] for p in rep_pols})
        rep_choice = st.selectbox("Select Republican", rep_options, index=min(1, len(rep_options) - 1))

        if rep_choice == "Custom Candidate...":
            rep_name = st.text_input("Custom Rep Name", value="Jordan Vance (R)")
            rep_preset = st.selectbox("Rep Fundraising Tier", list(FUNDRAISING_PRESETS.keys()), index=1)
            rep_base_money = FUNDRAISING_PRESETS[rep_preset]
            rep_idx = None
        else:
            rep_name = rep_choice
            rep_record = next(p for p in rep_pols if p["name"] == rep_choice)
            rep_idx = pols.index(rep_record)
            rep_base_money = max(rep_record["avg_receipts"] or 0.0, 500_000_000.0)
            st.caption(f"FEC Baseline: **${rep_base_money / 1e6:,.1f}M**")

        rep_shift = st.slider("Rep Fundraising What-If (%)", -50, 50, 0, step=5, key="rep_slider")
        rep_money = rep_base_money * (1 + rep_shift / 100.0)

    # Run GNN Predictions
    dem_raw = predict_candidate(model, data, dem_idx, "DEM", state_indices, dem_money)
    rep_raw = predict_candidate(model, data, rep_idx, "REP", state_indices, rep_money)

    results = []
    dem_ev, rep_ev = 0, 0
    for s, d_val, r_val in zip(state_codes, dem_raw, rep_raw):
        total = d_val + r_val + 1e-6
        d_pct = (d_val / total) * 100
        r_pct = (r_val / total) * 100
        margin = d_pct - r_pct  # Positive = Dem lead, Negative = Rep lead
        ev = EV_MAP[s]
        winner = dem_name if margin >= 0 else rep_name
        if margin >= 0:
            dem_ev += ev
        else:
            rep_ev += ev
        results.append({
            "State": s,
            "EV": ev,
            f"{dem_name} (%)": round(d_pct, 1),
            f"{rep_name} (%)": round(r_pct, 1),
            "Dem Margin (%)": round(margin, 1),
            "Projected Winner": winner,
        })

    res_df = pd.DataFrame(results)

    # Top Scoreboard
    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric(f"{dem_name} (D)", f"{dem_ev} EV", delta="270 to win" if dem_ev >= 270 else f"{dem_ev - 270} from 270")
    m2.metric(f"{rep_name} (R)", f"{rep_ev} EV", delta="270 to win" if rep_ev >= 270 else f"{rep_ev - 270} from 270")
    m3.metric("Simulated Spending", f"D: ${dem_money/1e6:.0f}M | R: ${rep_money/1e6:.0f}M")

    # Interactive US Map
    fig_map = px.choropleth(
        res_df,
        locations="State",
        locationmode="USA-states",
        color="Dem Margin (%)",
        scope="usa",
        color_continuous_scale=["#b2182b", "#f7f7f7", "#2166ac"],
        range_color=[-20, 20],
        hover_data=["EV", f"{dem_name} (%)", f"{rep_name} (%)", "Projected Winner"],
        title="Projected 2028 Electoral Map (Blue = Dem Margin, Red = Rep Margin)",
    )
    st.plotly_chart(fig_map, width="stretch")

    # Closest Swing States
    st.markdown("#### Closest Battleground States")
    swing_df = res_df.reindex(res_df["Dem Margin (%)"].abs().sort_values().index).head(10)
    st.dataframe(swing_df, width="stretch", hide_index=True)

# ======================== TAB 2: SENATE EXPLORER ========================
with tab2:
    st.subheader("Historical Senate Campaign Finance & Results")
    senate_df = edges_df[edges_df["office"].str.lower() == "senate"].copy()

    if senate_df.empty:
        st.info("No Senate records found in Neo4j.")
    else:
        f1, f2 = st.columns(2)
        states_avail = ["All"] + sorted(senate_df["state"].dropna().unique().tolist())
        parties_avail = ["All"] + sorted(senate_df["party"].dropna().unique().tolist())

        sel_state = f1.selectbox("Filter by State", states_avail)
        sel_party = f2.selectbox("Filter by Party", parties_avail)

        filtered = senate_df.copy()
        if sel_state != "All":
            filtered = filtered[filtered["state"] == sel_state]
        if sel_party != "All":
            filtered = filtered[filtered["party"] == sel_party]

        filtered["vote_share_pct"] = (filtered["vote_share"] * 100).round(1)

        fig_scatter = px.scatter(
            filtered,
            x="spent",
            y="vote_share_pct",
            color="party",
            hover_name="pol_name",
            hover_data=["state", "year", "receipts"],
            log_x=True,
            labels={"spent": "Total Spent ($ - Log Scale)", "vote_share_pct": "Vote Share (%)"},
            title="Senate Spending vs. Vote Share",
        )
        st.plotly_chart(fig_scatter, width="stretch")

        st.dataframe(
            filtered[["pol_name", "party", "state", "year", "receipts", "spent", "vote_share_pct"]],
            width="stretch",
            hide_index=True,
        )