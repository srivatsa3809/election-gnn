import os
import requests
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()

FEC_KEY = os.getenv("FEC_API_KEY")
CENSUS_KEY = os.getenv("CENSUS_API_KEY")
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_AUTH = (os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD"))

# Quick lookup: 2-letter state code -> FIPS code (matches Census API)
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

    try:
        data = res.json()
    except ValueError:
        print("Non-JSON response from Census API:")
        print(res.text[:500])
        raise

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


def load_into_neo4j(driver, states, candidates):
    with driver.session() as session:
        # 1. Load States (Districts)
        session.run("""
            UNWIND $rows AS row
            MERGE (g:District {geoid: row.geoid})
            SET g.name = row.name,
                g.median_income = row.median_income,
                g.level = 'state'
        """, rows=states)

        # 2. Load Politicians & link them to their State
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
                r.total_spent = row.disbursements
        """, rows=candidates)

    print(f"Loaded {len(states)} states and {len(candidates)} real 2024 Senate candidates into Neo4j!")


if __name__ == "__main__":
    states = fetch_census_states()
    candidates = fetch_fec_senate(cycle=2024, limit=50)
    with GraphDatabase.driver(NEO4J_URI, auth=NEO4J_AUTH) as driver:
        driver.verify_connectivity()
        load_into_neo4j(driver, states, candidates)