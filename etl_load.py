import os
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()

URI = os.getenv("NEO4J_URI")
AUTH = (os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD"))
DATA_DIR = Path("data")


def generate_sample_csvs():
    """Creates starter CSVs in ./data so you can test the pipeline immediately."""
    DATA_DIR.mkdir(exist_ok=True)

    pd.DataFrame([
        {"id": "S2OH00436", "name": "JD Vance", "party": "R", "office": "Senate"},
        {"id": "S6OH00163", "name": "Sherrod Brown", "party": "D", "office": "Senate"},
        {"id": "S2PA00638", "name": "John Fetterman", "party": "D", "office": "Senate"},
        {"id": "S2PA00539", "name": "Mehmet Oz", "party": "R", "office": "Senate"},
    ]).to_csv(DATA_DIR / "politicians.csv", index=False)

    pd.DataFrame([
        {"id": "C00781716", "name": "Protect Ohio Values PAC", "industry": "Tech/VC", "donor_type": "Super PAC"},
        {"id": "C00401224", "name": "ActBlue", "industry": "Grassroots", "donor_type": "PAC"},
        {"id": "C00694323", "name": "WinRed", "industry": "Grassroots", "donor_type": "PAC"},
        {"id": "C00571372", "name": "Senate Leadership Fund", "industry": "Party", "donor_type": "Super PAC"},
    ]).to_csv(DATA_DIR / "donors.csv", index=False)

    pd.DataFrame([
        {"geoid": "39", "name": "Ohio", "state": "OH", "level": "state", "median_income": 67769, "poverty_rate": 13.4, "pct_college": 31.1},
        {"geoid": "42", "name": "Pennsylvania", "state": "PA", "level": "state", "median_income": 73824, "poverty_rate": 12.0, "pct_college": 34.5},
    ]).to_csv(DATA_DIR / "districts.csv", index=False)

    pd.DataFrame([
        {"donor_id": "C00781716", "politician_id": "S2OH00436", "cycle": 2022, "amount": 15000000},
        {"donor_id": "C00694323", "politician_id": "S2OH00436", "cycle": 2022, "amount": 8500000},
        {"donor_id": "C00401224", "politician_id": "S6OH00163", "cycle": 2024, "amount": 22000000},
        {"donor_id": "C00401224", "politician_id": "S2PA00638", "cycle": 2022, "amount": 28000000},
        {"donor_id": "C00571372", "politician_id": "S2PA00539", "cycle": 2022, "amount": 24000000},
    ]).to_csv(DATA_DIR / "funding.csv", index=False)

    pd.DataFrame([
        {"politician_id": "S2OH00436", "geoid": "39", "cycle": 2022, "votes": 2192114, "vote_share": 0.530, "won": True, "total_spent": 15000000},
        {"politician_id": "S6OH00163", "geoid": "39", "cycle": 2024, "votes": 2650000, "vote_share": 0.465, "won": False, "total_spent": 48000000},
        {"politician_id": "S2PA00638", "geoid": "42", "cycle": 2022, "votes": 2751012, "vote_share": 0.512, "won": True, "total_spent": 53000000},
        {"politician_id": "S2PA00539", "geoid": "42", "cycle": 2022, "votes": 2487260, "vote_share": 0.463, "won": False, "total_spent": 62000000},
    ]).to_csv(DATA_DIR / "results.csv", index=False)

    print(f"Created sample CSVs in ./{DATA_DIR}/")


def load_to_neo4j(driver):
    politicians = pd.read_csv(DATA_DIR / "politicians.csv").to_dict("records")
    donors = pd.read_csv(DATA_DIR / "donors.csv").to_dict("records")
    districts = pd.read_csv(DATA_DIR / "districts.csv")
    districts["geoid"] = districts["geoid"].astype(str)  # keep leading zeros like "06"
    districts = districts.to_dict("records")

    funding = pd.read_csv(DATA_DIR / "funding.csv").to_dict("records")
    results = pd.read_csv(DATA_DIR / "results.csv")
    results["geoid"] = results["geoid"].astype(str)
    # Compute cost_per_vote cleanly in Python before loading
    results["cost_per_vote"] = (results["total_spent"] / results["votes"]).round(2)
    results = results.to_dict("records")

    with driver.session() as session:
        # 1. Constraints (safe to re-run)
        session.run("CREATE CONSTRAINT politician_id IF NOT EXISTS FOR (p:Politician) REQUIRE p.id IS UNIQUE")
        session.run("CREATE CONSTRAINT donor_id IF NOT EXISTS FOR (d:Donor) REQUIRE d.id IS UNIQUE")
        session.run("CREATE CONSTRAINT district_geoid IF NOT EXISTS FOR (g:District) REQUIRE g.geoid IS UNIQUE")

        # 2. Nodes (UNWIND batching)
        session.run("""
            UNWIND $rows AS row
            MERGE (p:Politician {id: row.id})
            SET p.name = row.name, p.party = row.party, p.office = row.office
        """, rows=politicians)

        session.run("""
            UNWIND $rows AS row
            MERGE (d:Donor {id: row.id})
            SET d.name = row.name, d.industry = row.industry, d.donor_type = row.donor_type
        """, rows=donors)

        session.run("""
            UNWIND $rows AS row
            MERGE (g:District {geoid: row.geoid})
            SET g.name = row.name, g.state = row.state, g.level = row.level,
                g.median_income = row.median_income,
                g.poverty_rate = row.poverty_rate,
                g.pct_college = row.pct_college
        """, rows=districts)

        # 3. Relationships (temporal cycle encoded on the edge)
        session.run("""
            UNWIND $rows AS row
            MATCH (d:Donor {id: row.donor_id})
            MATCH (p:Politician {id: row.politician_id})
            MERGE (d)-[f:FUNDED {cycle: row.cycle}]->(p)
            SET f.amount = row.amount
        """, rows=funding)

        session.run("""
            UNWIND $rows AS row
            MATCH (p:Politician {id: row.politician_id})
            MATCH (g:District {geoid: row.geoid})
            MERGE (p)-[r:RAN_IN {cycle: row.cycle}]->(g)
            SET r.votes = row.votes,
                r.vote_share = row.vote_share,
                r.won = row.won,
                r.total_spent = row.total_spent,
                r.cost_per_vote = row.cost_per_vote
        """, rows=results)

    print(
        f"Loaded {len(politicians)} politicians, {len(donors)} donors, "
        f"{len(districts)} districts, {len(funding)} funding edges, "
        f"and {len(results)} race results into Neo4j!"
    )


if __name__ == "__main__":
    if not (DATA_DIR / "politicians.csv").exists():
        generate_sample_csvs()

    with GraphDatabase.driver(URI, auth=AUTH) as driver:
        driver.verify_connectivity()
        load_to_neo4j(driver)