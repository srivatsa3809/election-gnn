import csv
import os
import re
import requests
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()

FEC_KEY = os.getenv("FEC_API_KEY")
CENSUS_KEY = os.getenv("CENSUS_API_KEY")
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_AUTH = (os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD"))

STATE_TO_FIPS = {
    "AL": "01", "AK": "02", "AZ": "04", "AR": "05", "CA": "06", "CO": "08",
    "CT": "09", "DE": "10", "FL": "12", "GA": "13", "HI": "15", "ID": "16",
    "IL": "17", "IN": "18", "IA": "19", "KS": "20", "KY": "21", "LA": "22",
    "ME": "23", "MD": "24", "MA": "25", "MI": "26", "MN": "27", "MS": "28",
    "MO": "29", "MT": "30", "NE": "31", "NV": "32", "NH": "33", "NJ": "34",
    "NM": "35", "NY": "36", "NC": "37", "ND": "38", "OH": "39", "OK": "40",
    "OR": "41", "PA": "42", "RI": "44", "SC": "45", "SD": "46", "TN": "47",
    "TX": "48", "UT": "49", "VT": "50", "VA": "51", "WA": "53", "WV": "54",
    "WI": "55", "WY": "56",
}


def fetch_census_states():
    """Pulls real 2023 ACS 1-Year median household income for all states."""
    url = "https://api.census.gov/data/2023/acs/acs1"
    fips_list = ",".join(STATE_TO_FIPS.values())
    params = {"get": "NAME,B19013_001E", "for": f"state:{fips_list}", "key": CENSUS_KEY}
    res = requests.get(url, params=params, timeout=15)
    res.raise_for_status()
    data = res.json()

    rows = []
    for name, income, fips in data[1:]:
        rows.append({
            "geoid": fips,
            "name": name,
            "median_income": int(income) if income and int(income) > 0 else 0,
        })
    return rows


def fetch_fec_senate(cycle=2024, limit=50):
    """Pulls top U.S. Senate fundraisers from the FEC API."""
    url = "https://api.open.fec.gov/v1/candidates/totals/"
    params = {
        "api_key": FEC_KEY,
        "office": "S",
        "cycle": cycle,
        "sort": "-receipts",
        "per_page": limit,
    }
    res = requests.get(url, params=params, timeout=15)
    res.raise_for_status()

    rows = []
    for c in res.json()["results"]:
        st = c.get("state")
        if st in STATE_TO_FIPS:
            rows.append({
                "id": c["candidate_id"],
                "name": c["name"],
                "party": c.get("party", "UNK"),
                "state": st,
                "geoid": STATE_TO_FIPS[st],
                "cycle": cycle,
                "receipts": float(c.get("receipts") or 0.0),
                "disbursements": float(c.get("disbursements") or 0.0),
            })
    return rows


def load_senate_vote_shares(csv_path="data/1976-2024-senate-state.csv", year=2024):
    """Returns dict mapping (geoid, LAST_NAME) -> vote_share (0.0 to 1.0)."""
    lookup = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["year"] != str(year):
                continue
            if row["stage"].strip().lower() != "gen":
                continue
            if row["writein"].strip().lower() == "true":
                continue

            total = float(row["totalvotes"] or 0)
            votes = float(row["candidatevotes"] or 0)
            if total <= 0:
                continue

            geoid = row["state_fips"].zfill(2)
            parts = re.sub(r"[^A-Z\s]", "", row["candidate"].upper()).split()
            parts = [p for p in parts if p not in {"JR", "SR", "II", "III", "IV"}]
            if not parts:
                continue
            last_name = parts[-1]

            key = (geoid, last_name)
            lookup[key] = max(lookup.get(key, 0.0), votes / total)
    return lookup


def attach_vote_shares(candidates, vote_lookup):
    """Matches FEC candidates to CSV vote_share via (geoid, LAST_NAME)."""
    matched = 0
    for c in candidates:
        last_part = c["name"].upper().split(",")[0]
        last_name = re.sub(r"[^A-Z\s]", "", last_part).strip().split()[-1]
        share = vote_lookup.get((c["geoid"], last_name))
        c["vote_share"] = share
        if share is not None:
            matched += 1
        else:
            print(f"  [unmatched] {c['name']} ({c['state']})")
    print(f"Matched {matched}/{len(candidates)} candidates to real 2024 vote_share.")
    return candidates


def load_into_neo4j(driver, states, candidates):
    with driver.session() as session:
        session.run("""
            UNWIND $rows AS row
            MERGE (g:District {geoid: row.geoid})
            SET g.name = row.name,
                g.median_income = row.median_income,
                g.level = 'state'
        """, rows=states)

        session.run("""
            UNWIND $rows AS row
            MERGE (p:Politician {id: row.id})
            SET p.name = row.name,
                p.party = row.party,
                p.office = 'Senate'
            WITH p, row
            MATCH (g:District {geoid: row.geoid})
            MERGE (p)-[r:RAN_IN {cycle: row.cycle}]->(g)
            SET r.receipts = row.receipts,
                r.total_spent = row.disbursements,
                r.vote_share = row.vote_share
        """, rows=candidates)

    print(f"Loaded {len(states)} states and {len(candidates)} real 2024 Senate candidates into Neo4j!")


if __name__ == "__main__":
    states = fetch_census_states()
    candidates = fetch_fec_senate(cycle=2024, limit=50)
    vote_lookup = load_senate_vote_shares("data/1976-2024-senate-state.csv", year=2024)
    candidates = attach_vote_shares(candidates, vote_lookup)

    with GraphDatabase.driver(NEO4J_URI, auth=NEO4J_AUTH) as driver:
        driver.verify_connectivity()
        load_into_neo4j(driver, states, candidates)