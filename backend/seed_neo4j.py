import os
from pathlib import Path
from dotenv import load_dotenv
from neo4j import GraphDatabase

env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

URI = os.getenv("NEO4J_URI")
USER = os.getenv("NEO4J_USERNAME") or os.getenv("NEO4J_USER", "neo4j")
PASSWORD = os.getenv("NEO4J_PASSWORD")

# All 50 States + DC = 538 EVs
# (abbr, name, ev, poll_close_wave_et, median_income, hist_dem_lean, hist_rep_lean)
STATES = [
    ("AL", "Alabama", 9, "20:00", 62000, 0.35, 0.64),
    ("AK", "Alaska", 3, "01:00", 86000, 0.42, 0.55),
    ("AZ", "Arizona", 11, "21:00", 77000, 0.48, 0.51),
    ("AR", "Arkansas", 6, "20:30", 58000, 0.34, 0.64),
    ("CA", "California", 54, "23:00", 95000, 0.60, 0.38),
    ("CO", "Colorado", 10, "21:00", 92000, 0.55, 0.43),
    ("CT", "Connecticut", 7, "20:00", 91000, 0.57, 0.41),
    ("DE", "Delaware", 3, "20:00", 81000, 0.57, 0.41),
    ("DC", "District of Columbia", 3, "20:00", 108000, 0.91, 0.07),
    ("FL", "Florida", 30, "20:00", 73000, 0.44, 0.55),
    ("GA", "Georgia", 16, "19:00", 74000, 0.49, 0.50),
    ("HI", "Hawaii", 4, "00:00", 95000, 0.61, 0.37),
    ("ID", "Idaho", 4, "23:00", 74000, 0.31, 0.67),
    ("IL", "Illinois", 19, "20:00", 80000, 0.56, 0.43),
    ("IN", "Indiana", 11, "19:00", 69000, 0.40, 0.58),
    ("IA", "Iowa", 6, "21:00", 71000, 0.44, 0.55),
    ("KS", "Kansas", 6, "21:00", 70000, 0.41, 0.57),
    ("KY", "Kentucky", 8, "19:00", 61000, 0.35, 0.64),
    ("LA", "Louisiana", 8, "21:00", 58000, 0.39, 0.60),
    ("ME", "Maine", 4, "20:00", 73000, 0.53, 0.45),
    ("MD", "Maryland", 10, "20:00", 98000, 0.63, 0.35),
    ("MA", "Massachusetts", 11, "20:00", 99000, 0.62, 0.36),
    ("MI", "Michigan", 15, "21:00", 69000, 0.49, 0.50),
    ("MN", "Minnesota", 10, "21:00", 85000, 0.52, 0.46),
    ("MS", "Mississippi", 6, "20:00", 54000, 0.39, 0.60),
    ("MO", "Missouri", 10, "20:00", 68000, 0.41, 0.58),
    ("MT", "Montana", 4, "22:00", 70000, 0.39, 0.58),
    ("NE", "Nebraska", 5, "21:00", 74000, 0.39, 0.59),
    ("NV", "Nevada", 6, "22:00", 76000, 0.49, 0.50),
    ("NH", "New Hampshire", 4, "20:00", 96000, 0.52, 0.47),
    ("NJ", "New Jersey", 14, "20:00", 99000, 0.54, 0.45),
    ("NM", "New Mexico", 5, "21:00", 62000, 0.53, 0.45),
    ("NY", "New York", 28, "21:00", 82000, 0.57, 0.42),
    ("NC", "North Carolina", 16, "19:30", 70000, 0.48, 0.51),
    ("ND", "North Dakota", 3, "21:00", 76000, 0.31, 0.67),
    ("OH", "Ohio", 17, "19:30", 67000, 0.44, 0.55),
    ("OK", "Oklahoma", 7, "20:00", 62000, 0.32, 0.66),
    ("OR", "Oregon", 8, "23:00", 80000, 0.56, 0.42),
    ("PA", "Pennsylvania", 19, "20:00", 73000, 0.49, 0.50),
    ("RI", "Rhode Island", 4, "20:00", 84000, 0.56, 0.42),
    ("SC", "South Carolina", 9, "19:00", 67000, 0.41, 0.58),
    ("SD", "South Dakota", 3, "21:00", 71000, 0.35, 0.63),
    ("TN", "Tennessee", 11, "20:00", 67000, 0.36, 0.63),
    ("TX", "Texas", 40, "21:00", 75000, 0.44, 0.55),
    ("UT", "Utah", 6, "22:00", 93000, 0.38, 0.59),
    ("VT", "Vermont", 3, "19:00", 81000, 0.64, 0.33),
    ("VA", "Virginia", 13, "19:00", 89000, 0.53, 0.46),
    ("WA", "Washington", 12, "23:00", 94000, 0.58, 0.40),
    ("WV", "West Virginia", 4, "19:30", 55000, 0.29, 0.70),
    ("WI", "Wisconsin", 10, "21:00", 74000, 0.49, 0.50),
    ("WY", "Wyoming", 3, "21:00", 72000, 0.26, 0.72),
]

assert sum(s[2] for s in STATES) == 538, "EV total must equal 538!"

# Balanced 2028 Presidential Roster (10 Democrats, 10 Republicans)
CANDIDATES = [
    # Democrats
    ("Kamala Harris", "DEM", "CA", "Former Vice President"),
    ("Gavin Newsom", "DEM", "CA", "Governor of California"),
    ("Josh Shapiro", "DEM", "PA", "Governor of Pennsylvania"),
    ("Pete Buttigieg", "DEM", "MI", "Former Secretary of Transportation"),
    ("Jon Ossoff", "DEM", "GA", "U.S. Senator from Georgia"),
    ("Andy Beshear", "DEM", "KY", "Governor of Kentucky"),
    ("JB Pritzker", "DEM", "IL", "Governor of Illinois"),
    ("Wes Moore", "DEM", "MD", "Governor of Maryland"),
    ("Rahm Emanuel", "DEM", "IL", "Former Ambassador & Chicago Mayor"),
    ("Ro Khanna", "DEM", "CA", "U.S. Representative from California"),
    # Republicans
    ("JD Vance", "REP", "OH", "Vice President"),
    ("Marco Rubio", "REP", "FL", "Secretary of State"),
    ("Ron DeSantis", "REP", "FL", "Governor of Florida"),
    ("Ted Cruz", "REP", "TX", "U.S. Senator from Texas"),
    ("Glenn Youngkin", "REP", "VA", "Former Governor of Virginia"),
    ("Brian Kemp", "REP", "GA", "Governor of Georgia"),
    ("Nikki Haley", "REP", "SC", "Former UN Ambassador & SC Governor"),
    ("Josh Hawley", "REP", "MO", "U.S. Senator from Missouri"),
    ("Tim Scott", "REP", "SC", "U.S. Senator from South Carolina"),
    ("Sarah Huckabee Sanders", "REP", "AR", "Governor of Arkansas"),
]

# Multi-sector Donor Coalitions & the states where their spending has highest leverage
DONORS = [
    ("Small-Dollar Grassroots", "grassroots", ["PA", "MI", "WI", "GA", "AZ", "NV", "NC", "NH"]),
    ("National Super PACs", "super_pac", ["PA", "GA", "NC", "AZ", "MI", "WI", "NV", "FL", "TX"]),
    ("Labor & Union PACs", "labor", ["MI", "PA", "WI", "NV", "OH", "MN", "IL"]),
    ("Tech & Innovation PACs", "tech", ["AZ", "NC", "VA", "GA", "CO", "CA", "WA", "TX"]),
    ("Energy & Industrial PACs", "energy", ["PA", "TX", "OH", "WV", "NM", "AK", "LA", "NC"]),
    ("Finance & Business PACs", "finance", ["NY", "NJ", "CT", "VA", "NC", "GA", "FL", "AZ"]),
]


def seed():
    driver = GraphDatabase.driver(URI, auth=(USER, PASSWORD))
    with driver.session() as session:
        print("Clearing old graph...")
        session.run("MATCH (n) DETACH DELETE n")

        print("Seeding 50 States + DC (538 EVs)...")
        session.run("""
            UNWIND $states AS s
            CREATE (:District {
                state_abbr: s.abbr,
                name: s.name,
                ev: s.ev,
                poll_close_et: s.wave,
                median_income: s.income,
                hist_dem_lean: s.dem,
                hist_rep_lean: s.rep
            })
        """, states=[
            {"abbr": a, "name": n, "ev": ev, "wave": w, "income": inc, "dem": d, "rep": r}
            for a, n, ev, w, inc, d, r in STATES
        ])

        print("Seeding 20 Presidential Candidates...")
        session.run("""
            UNWIND $cands AS c
            CREATE (:Politician {
                name: c.name,
                party: c.party,
                home_state: c.home_state,
                title: c.title,
                office: 'President'
            })
        """, cands=[
            {"name": n, "party": p, "home_state": hs, "title": t}
            for n, p, hs, t in CANDIDATES
        ])

        print("Seeding Donor Coalitions & State Influence Edges...")
        for name, slug, target_states in DONORS:
            session.run("""
                CREATE (don:Donor {name: $name, slug: $slug})
                WITH don
                MATCH (d:District)
                WHERE d.state_abbr IN $states
                CREATE (don)-[:INFLUENCES {weight: 1.5}]->(d)
            """, name=name, slug=slug, states=target_states)

        print("Seeding Historical Presidential Edges across all 51 jurisdictions...")
        session.run("""
            MATCH (p:Politician), (d:District)
            WITH p, d,
                 CASE WHEN p.party = 'DEM' THEN d.hist_dem_lean ELSE d.hist_rep_lean END AS base_share,
                 CASE WHEN p.home_state = d.state_abbr THEN 0.03 ELSE 0.0 END AS home_boost
            CREATE (p)-[:RAN_IN {
                year: 2024,
                receipts: 15000000.0,
                total_spent: 12000000.0,
                vote_share: CASE
                    WHEN base_share + home_boost > 0.95 THEN 0.95
                    ELSE base_share + home_boost
                END
            }]->(d)
        """)

        counts = session.run("""
            MATCH (d:District) WITH count(d) AS states, sum(d.ev) AS total_ev
            MATCH (p:Politician) WITH states, total_ev, count(p) AS pols
            MATCH (don:Donor) RETURN states, total_ev, pols, count(don) AS donors
        """).single()
        print(f"DONE -> States: {counts['states']} | Total EVs: {counts['total_ev']} | Candidates: {counts['pols']} | Donors: {counts['donors']}")

    driver.close()


if __name__ == "__main__":
    seed()