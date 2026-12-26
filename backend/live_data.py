import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import requests
from dotenv import load_dotenv

load_dotenv()

FEC_API_KEY = os.getenv("FEC_API_KEY", "DEMO_KEY")
FRED_API_KEY = os.getenv("FRED_API_KEY", "")

FEC_BASE = "https://api.open.fec.gov/v1"
FRED_BASE = "https://api.stlouisfed.org/fred/series/observations"

# 24-hour in-memory cache so startup and refreshes stay instant
_CACHE_TTL_SECONDS = 60 * 60 * 24
_macro_cache: Dict[str, Any] = {"ts": 0.0, "data": None}
_fec_cache: Dict[str, Any] = {"ts": 0.0, "data": None}

# Region lookup for inductive feature generation (matches V3 Politician schema)
STATE_TO_REGION = {
    "PA": "RUST_BELT", "MI": "RUST_BELT", "WI": "RUST_BELT", "OH": "RUST_BELT",
    "IN": "RUST_BELT", "IL": "RUST_BELT", "MN": "RUST_BELT", "IA": "RUST_BELT",
    "AZ": "SUN_BELT", "NV": "SUN_BELT", "GA": "SUN_BELT", "NC": "SUN_BELT",
    "TX": "SUN_BELT", "FL": "SUN_BELT", "NM": "SUN_BELT", "CO": "SUN_BELT",
    "CA": "COASTAL", "NY": "COASTAL", "NJ": "COASTAL", "MA": "COASTAL",
    "CT": "COASTAL", "WA": "COASTAL", "OR": "COASTAL", "MD": "COASTAL",
    "VA": "COASTAL", "DE": "COASTAL", "RI": "COASTAL", "VT": "COASTAL",
    "NH": "COASTAL", "ME": "COASTAL", "HI": "COASTAL", "DC": "COASTAL",
}


# ---------------------------------------------------------------------------
# 1. FRED MACROECONOMIC FEED -> DEFAULT NATIONAL ENVIRONMENT INDEX
# ---------------------------------------------------------------------------
def _fetch_fred_latest(series_id: str, limit: int = 1) -> Optional[List[Dict[str, str]]]:
    """Fetch the latest non-missing observation(s) for a FRED series."""
    if not FRED_API_KEY:
        return None
    try:
        resp = requests.get(
            FRED_BASE,
            params={
                "series_id": series_id,
                "api_key": FRED_API_KEY,
                "file_type": "json",
                "sort_order": "desc",
                "limit": limit + 3,  # buffer in case latest point is "."
            },
            timeout=6,
        )
        resp.raise_for_status()
        obs = [o for o in resp.json().get("observations", []) if o.get("value") not in (".", None, "")]
        return obs[:limit] if obs else None
    except Exception:
        return None


def get_fred_macro_environment(incumbent_party: str = "REP") -> Dict[str, Any]:
    """
    Pulls live FRED indicators (UMCSENT, UNRATE, CPIAUCSL YoY, Real GDP growth)
    and computes a fundamentals-based default National Environment score (-6 to +6,
    where positive = Democratic advantage, negative = Republican advantage).
    """
    now = time.time()
    if _macro_cache["data"] and (now - _macro_cache["ts"] < _CACHE_TTL_SECONDS):
        return _macro_cache["data"]

    # Sensible baseline fallbacks if FRED_API_KEY is unset or network is offline
    indicators = {
        "consumer_sentiment": {"value": 51.5, "date": "fallback", "series": "UMCSENT"},
        "unemployment_rate": {"value": 4.2, "date": "fallback", "series": "UNRATE"},
        "cpi_yoy_pct": {"value": 2.9, "date": "fallback", "series": "CPIAUCSL"},
        "real_gdp_growth_pct": {"value": 2.1, "date": "fallback", "series": "A191RL1Q225SBEA"},
    }
    live_hits = 0

    # Consumer Sentiment (University of Michigan)
    umcsent = _fetch_fred_latest("UMCSENT", limit=1)
    if umcsent:
        indicators["consumer_sentiment"] = {
            "value": round(float(umcsent[0]["value"]), 1),
            "date": umcsent[0]["date"],
            "series": "UMCSENT",
        }
        live_hits += 1

    # National Unemployment Rate
    unrate = _fetch_fred_latest("UNRATE", limit=1)
    if unrate:
        indicators["unemployment_rate"] = {
            "value": round(float(unrate[0]["value"]), 1),
            "date": unrate[0]["date"],
            "series": "UNRATE",
        }
        live_hits += 1

    # CPI Inflation (Year-over-Year % change using last 13 monthly readings)
    cpi = _fetch_fred_latest("CPIAUCSL", limit=13)
    if cpi and len(cpi) >= 13:
        latest_cpi = float(cpi[0]["value"])
        year_ago_cpi = float(cpi[12]["value"])
        yoy = ((latest_cpi - year_ago_cpi) / year_ago_cpi) * 100.0
        indicators["cpi_yoy_pct"] = {
            "value": round(yoy, 2),
            "date": cpi[0]["date"],
            "series": "CPIAUCSL",
        }
        live_hits += 1

    # Real GDP Quarterly Annualized % Change
    gdp = _fetch_fred_latest("A191RL1Q225SBEA", limit=1)
    if gdp:
        indicators["real_gdp_growth_pct"] = {
            "value": round(float(gdp[0]["value"]), 2),
            "date": gdp[0]["date"],
            "series": "A191RL1Q225SBEA",
        }
        live_hits += 1

    # Fundamentals formula (inspired by political economy forecasting models):
    # Positive incumbent_score favors the White House incumbent party.
    sent_term = (indicators["consumer_sentiment"]["value"] - 72.0) * 0.06
    unemp_term = (4.2 - indicators["unemployment_rate"]["value"]) * 0.70
    infl_term = (2.5 - indicators["cpi_yoy_pct"]["value"]) * 0.55
    gdp_term = (indicators["real_gdp_growth_pct"]["value"] - 2.0) * 0.35

    incumbent_score = max(-6.0, min(6.0, sent_term + unemp_term + infl_term + gdp_term))
    # Convert to our simulator's sign convention (+ = DEM advantage, - = REP advantage)
    default_national_env = round(
        incumbent_score if incumbent_party == "DEM" else -incumbent_score, 1
    )

    result = {
        "source": "FRED Live API" if live_hits > 0 else "FRED Fallback Baseline",
        "live_series_synced": live_hits,
        "synced_at": datetime.now(timezone.utc).isoformat(),
        "default_national_env": default_national_env,
        "indicators": indicators,
    }
    _macro_cache["ts"] = now
    _macro_cache["data"] = result
    return result


def get_state_unemployment_rate(state_abbr: str, fallback: float = 4.0) -> float:
    """Optional helper for seeding/refreshing live state unemployment ({ST}UR) from FRED."""
    obs = _fetch_fred_latest(f"{state_abbr.upper()}UR", limit=1)
    if obs:
        try:
            return round(float(obs[0]["value"]), 1)
        except ValueError:
            return fallback
    return fallback


# ---------------------------------------------------------------------------
# 2. OPENFEC CAMPAIGN FINANCE FEED -> DEFAULT DONOR COALITION SLIDERS ($M)
# ---------------------------------------------------------------------------
def get_openfec_donor_defaults(cycle: int = 2026) -> Dict[str, Any]:
    """
    Queries OpenFEC /v1/totals/by_entity/ for federal spending totals in the
    most recent completed/active cycle and maps them into realistic $M defaults
    for the 6 donor coalitions in the simulator.
    """
    now = time.time()
    if _fec_cache["data"] and (now - _fec_cache["ts"] < _CACHE_TTL_SECONDS):
        return _fec_cache["data"]

    # Fallback defaults ($M) if OpenFEC is unavailable
    dem_defaults = {
        "Grassroots Small Donors": 115.0,
        "Super PACs & Megadonors": 95.0,
        "Labor & Union PACs": 70.0,
        "Tech & Innovation PACs": 60.0,
        "Energy & Manufacturing PACs": 35.0,
        "Finance & Wall Street PACs": 55.0,
    }
    rep_defaults = {
        "Grassroots Small Donors": 95.0,
        "Super PACs & Megadonors": 110.0,
        "Labor & Union PACs": 25.0,
        "Tech & Innovation PACs": 55.0,
        "Energy & Manufacturing PACs": 85.0,
        "Finance & Wall Street PACs": 75.0,
    }

    fec_summary = {
        "cycle": cycle,
        "party_disbursements_m": None,
        "pac_disbursements_m": None,
        "independent_expenditures_m": None,
    }
    is_live = False

    try:
        resp = requests.get(
            f"{FEC_BASE}/totals/by_entity/",
            params={"api_key": FEC_API_KEY, "cycle": cycle, "per_page": 20},
            timeout=8,
        )
        resp.raise_for_status()
        results = resp.json().get("results", [])
        if results:
            row = results[0]
            party_m = round((row.get("cumulative_party_disbursements") or 0) / 1e6, 1)
            pac_m = round((row.get("cumulative_pac_disbursements") or 0) / 1e6, 1)
            ie_m = round((row.get("cumulative_independent_expenditures") or 0) / 1e6, 1)

            if party_m > 0 or pac_m > 0:
                is_live = True
                fec_summary = {
                    "cycle": cycle,
                    "party_disbursements_m": party_m,
                    "pac_disbursements_m": pac_m,
                    "independent_expenditures_m": ie_m,
                }
                # Scale simulator sliders proportionally to live FEC totals (clamped to 15-250M)
                super_pac_scale = max(40.0, min(220.0, round(ie_m * 0.08, 1))) if ie_m else 100.0
                grassroots_scale = max(40.0, min(220.0, round(party_m * 0.09, 1))) if party_m else 100.0
                pac_sector_scale = max(25.0, min(180.0, round(pac_m * 0.015, 1))) if pac_m else 60.0

                dem_defaults["Grassroots Small Donors"] = round(grassroots_scale * 1.08, 1)
                rep_defaults["Grassroots Small Donors"] = round(grassroots_scale * 0.92, 1)
                dem_defaults["Super PACs & Megadonors"] = round(super_pac_scale * 0.95, 1)
                rep_defaults["Super PACs & Megadonors"] = round(super_pac_scale * 1.05, 1)
                dem_defaults["Labor & Union PACs"] = round(pac_sector_scale * 1.15, 1)
                rep_defaults["Labor & Union PACs"] = round(pac_sector_scale * 0.35, 1)
                dem_defaults["Energy & Manufacturing PACs"] = round(pac_sector_scale * 0.55, 1)
                rep_defaults["Energy & Manufacturing PACs"] = round(pac_sector_scale * 1.35, 1)
                dem_defaults["Tech & Innovation PACs"] = round(pac_sector_scale * 0.95, 1)
                rep_defaults["Tech & Innovation PACs"] = round(pac_sector_scale * 0.85, 1)
                dem_defaults["Finance & Wall Street PACs"] = round(pac_sector_scale * 0.85, 1)
                rep_defaults["Finance & Wall Street PACs"] = round(pac_sector_scale * 1.15, 1)
    except Exception:
        pass

    result = {
        "source": "OpenFEC Live API" if is_live else "OpenFEC Fallback Baseline",
        "synced_at": datetime.now(timezone.utc).isoformat(),
        "fec_summary": fec_summary,
        "default_dem_donors": dem_defaults,
        "default_rep_donors": rep_defaults,
    }
    _fec_cache["ts"] = now
    _fec_cache["data"] = result
    return result


# ---------------------------------------------------------------------------
# 3. LIVE ANY-POLITICIAN LOOKUP VIA OPENFEC (/v1/candidates/search/)
# ---------------------------------------------------------------------------
def _normalize_fec_name(raw_name: str) -> str:
    """Converts FEC 'LAST, FIRST MIDDLE' format into 'First Last'."""
    if "," in raw_name:
        parts = [p.strip() for p in raw_name.split(",", 1)]
        first = parts[1].split()[0] if parts[1] else ""
        last = parts[0]
        return f"{first} {last}".strip().title()
    return raw_name.strip().title()


def _office_code_to_archetype(office: str) -> str:
    return {"P": "EXECUTIVE", "S": "SENATOR", "H": "REPRESENTATIVE"}.get(office, "OTHER")


def _receipts_to_fundraising_tier(receipts: float) -> float:
    """Maps total FEC receipts into a normalized 0.1 - 1.0 fundraising tier for the GNN."""
    if receipts >= 50_000_000:
        return 1.0
    if receipts >= 15_000_000:
        return 0.85
    if receipts >= 5_000_000:
        return 0.70
    if receipts >= 1_000_000:
        return 0.50
    if receipts >= 250_000:
        return 0.35
    return 0.20


def search_fec_candidates(
    query: str,
    party: Optional[str] = None,
    limit: int = 10,
) -> List[Dict[str, Any]]:
    """
    Searches OpenFEC for ANY federal politician (President, U.S. Senate, U.S. House)
    and returns normalized feature profiles ready for inductive GNN inference.
    """
    params: Dict[str, Any] = {
        "api_key": FEC_API_KEY,
        "q": query.strip(),
        "per_page": min(limit, 20),
        "sort": "-cycles",
        "has_raised_funds": "true",
    }
    if party and party.upper() in ("DEM", "REP"):
        params["party"] = party.upper()

    try:
        resp = requests.get(f"{FEC_BASE}/candidates/search/", params=params, timeout=8)
        resp.raise_for_status()
        rows = resp.json().get("results", [])
    except Exception:
        return []

    candidates: List[Dict[str, Any]] = []
    for row in rows:
        raw_party = (row.get("party") or "").upper()
        if raw_party not in ("DEM", "REP"):
            continue
        state = (row.get("state") or "US").upper()
        if state == "US":
            state = "DC"
        office_code = row.get("office") or "H"
        cand_id = row.get("candidate_id")

        # Pull latest fundraising total if available
        receipts = 0.0
        try:
            tot_resp = requests.get(
                f"{FEC_BASE}/candidate/{cand_id}/totals/",
                params={"api_key": FEC_API_KEY, "per_page": 1, "sort": "-cycle"},
                timeout=4,
            )
            if tot_resp.ok:
                tot_rows = tot_resp.json().get("results", [])
                if tot_rows:
                    receipts = float(tot_rows[0].get("receipts") or 0.0)
        except Exception:
            pass

        candidates.append(
            {
                "candidate_id": cand_id,
                "name": _normalize_fec_name(row.get("name", "Unknown")),
                "party": raw_party,
                "home_state": state,
                "office_archetype": _office_code_to_archetype(office_code),
                "role": f"{row.get('office_full', 'Federal Candidate')} ({state})",
                "region": STATE_TO_REGION.get(state, "SOUTH_PLAINS"),
                "ideology_index": -0.35 if raw_party == "DEM" else 0.35,  # user-adjustable in UI
                "fundraising_tier": _receipts_to_fundraising_tier(receipts),
                "fec_receipts_usd": round(receipts, 2),
                "source": "OpenFEC Live",
            }
        )

    return candidates