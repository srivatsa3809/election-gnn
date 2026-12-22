import os
import requests
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("FEC_API_KEY")

url = "https://api.open.fec.gov/v1/candidates/totals/"
params = {
    "api_key": api_key,
    "office": "S",       # S = U.S. Senate
    "cycle": 2024,
    "sort": "-receipts", # highest fundraising first
    "per_page": 5,
}

res = requests.get(url, params=params)
res.raise_for_status()

for c in res.json()["results"]:
    print(f"{c['name']} ({c['party']}) - {c['state']}: ${c['receipts']:,.0f}")