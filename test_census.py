import os
import requests
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("CENSUS_API_KEY")

url = "https://api.census.gov/data/2023/acs/acs1"
params = {
    "get": "NAME,B19013_001E",
    "for": "state:39,42,48",  # 39=OH, 42=PA, 48=TX
    "key": api_key,
}

res = requests.get(url, params=params, timeout=15)
res.raise_for_status()

for name, income, state_fips in res.json()[1:]:
    print(f"{name} (FIPS {state_fips}): Median Income = ${int(income):,}")