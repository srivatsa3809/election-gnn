"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { geoPath } from "d3-geo";
import { feature } from "topojson-client";
import usAtlas from "us-atlas/states-albers-10m.json";
import {
  Play,
  Pause,
  RotateCcw,
  Zap,
  Radio,
  DollarSign,
  Trophy,
  Info,
} from "lucide-react";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

const FIPS_TO_ABBR: Record<string, string> = {
  "01": "AL", "02": "AK", "04": "AZ", "05": "AR", "06": "CA",
  "08": "CO", "09": "CT", "10": "DE", "11": "DC", "12": "FL",
  "13": "GA", "15": "HI", "16": "ID", "17": "IL", "18": "IN",
  "19": "IA", "20": "KS", "21": "KY", "22": "LA", "23": "ME",
  "24": "MD", "25": "MA", "26": "MI", "27": "MN", "28": "MS",
  "29": "MO", "30": "MT", "31": "NE", "32": "NV", "33": "NH",
  "34": "NJ", "35": "NM", "36": "NY", "37": "NC", "38": "ND",
  "39": "OH", "40": "OK", "41": "OR", "42": "PA", "44": "RI",
  "45": "SC", "46": "SD", "47": "TN", "48": "TX", "49": "UT",
  "50": "VT", "51": "VA", "53": "WA", "54": "WV", "55": "WI",
  "56": "WY",
};

interface Candidate {
  name: string;
  party: "DEM" | "REP";
  home_state: string;
  title: string;
}

interface DonorMeta {
  name: string;
  slug: string;
  target_states: string[];
}

interface Wave {
  time: string;
  label: string;
}

interface StateResult {
  state_abbr: string;
  name: string;
  ev: number;
  poll_close_et: string;
  poll_close_label: string;
  median_income: number;
  dem_pct: number;
  rep_pct: number;
  margin: number;
  gnn_base_margin: number;
  home_shift: number;
  donor_shift: number;
  winner: "DEM" | "REP";
  rating: string;
  is_battleground: boolean;
  top_donors: { slug: string; name: string; impact: number; targeted: boolean }[];
}

interface SimulationResponse {
  dem_candidate: Candidate;
  rep_candidate: Candidate;
  dem_ev: number;
  rep_ev: number;
  total_ev: number;
  winner: "DEM" | "REP" | "TIE";
  waves: Wave[];
  states: StateResult[];
}

function getStateFill(state: StateResult | undefined, revealed: boolean): string {
  if (!state || !revealed) return "#1e293b";
  const m = state.margin;
  if (m >= 12) return "#1d4ed8"; // Safe D
  if (m >= 6) return "#2563eb";  // Likely D
  if (m >= 2) return "#3b82f6";  // Lean D
  if (m >= 0) return "#93c5fd";  // Tilt D
  if (m > -2) return "#fca5a5";  // Tilt R
  if (m > -6) return "#ef4444";  // Lean R
  if (m > -12) return "#dc2626"; // Likely R
  return "#991b1b";              // Safe R
}

export default function ElectionNightPage() {
  const [candidates, setCandidates] = useState<Candidate[]>([]);
  const [donors, setDonors] = useState<DonorMeta[]>([]);
  const [waves, setWaves] = useState<Wave[]>([]);

  const [demCandidate, setDemCandidate] = useState("Josh Shapiro");
  const [repCandidate, setRepCandidate] = useState("JD Vance");
  const [demDonors, setDemDonors] = useState<Record<string, number>>({});
  const [repDonors, setRepDonors] = useState<Record<string, number>>({});
  const [nationalEnv, setNationalEnv] = useState(0);

  const [sim, setSim] = useState<SimulationResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Live Election Night wave playback state
  // revealedWaveIdx = -1 means polls not closed yet; >= waves.length - 1 means all 51 called
  const [revealedWaveIdx, setRevealedWaveIdx] = useState<number>(99);
  const [isPlaying, setIsPlaying] = useState(false);
  const [speedMs, setSpeedMs] = useState(1400);
  const [selectedAbbr, setSelectedAbbr] = useState<string>("PA");
  const [hoveredAbbr, setHoveredAbbr] = useState<string | null>(null);

  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);

  // Build pre-projected SVG paths from us-atlas once
  const mapPaths = useMemo(() => {
    type AtlasTopology = Parameters<typeof feature>[0];
    type AtlasObject = Parameters<typeof feature>[1];
    const topology = usAtlas as unknown as AtlasTopology & {
      objects: { states: AtlasObject };
    };
    const geo = feature(topology, topology.objects.states);
    const pathGen = geoPath();

    if (!("features" in geo)) return [];
    return geo.features
      .map((f) => {
        const fips = String(f.id ?? "").padStart(2, "0");
        const abbr = FIPS_TO_ABBR[fips];
        if (!abbr) return null;
        const d = pathGen(f as Parameters<typeof pathGen>[0]) || "";
        return { abbr, d };
      })
      .filter((x): x is { abbr: string; d: string } => x !== null);
  }, []);

  // Load metadata from FastAPI
  useEffect(() => {
    async function init() {
      try {
        const res = await fetch(`${API_URL}/api/metadata`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const meta = await res.json();
        setCandidates(meta.candidates);
        setDonors(meta.donors);
        setWaves(meta.waves);

        const defaultSpend: Record<string, number> = {};
        meta.donors.forEach((d: DonorMeta) => {
          defaultSpend[d.slug] = 60;
        });
        setDemDonors(defaultSpend);
        setRepDonors({ ...defaultSpend });
        setRevealedWaveIdx(meta.waves.length - 1);
      } catch (err) {
        setError(
          `Could not connect to FastAPI backend at ${API_URL}. Make sure uvicorn is running.`
        );
        console.error(err);
      } finally {
        setLoading(false);
      }
    }
    init();
  }, []);

  // Re-run GNN simulation whenever matchup, donor sliders, or national environment change
  useEffect(() => {
    if (!donors.length) return;
    const controller = new AbortController();

    async function runSim() {
      try {
        const res = await fetch(`${API_URL}/api/simulate`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            dem_candidate: demCandidate,
            rep_candidate: repCandidate,
            dem_donors: demDonors,
            rep_donors: repDonors,
            national_env: nationalEnv,
          }),
          signal: controller.signal,
        });
        if (!res.ok) throw new Error(`Simulation failed (${res.status})`);
        const data: SimulationResponse = await res.json();
        setSim(data);
        setError(null);
      } catch (err) {
        if ((err as Error).name !== "AbortError") {
          console.error(err);
        }
      }
    }

    const debounce = setTimeout(runSim, 120);
    return () => {
      clearTimeout(debounce);
      controller.abort();
    };
  }, [demCandidate, repCandidate, demDonors, repDonors, nationalEnv, donors.length]);

  // Election Night wave-by-wave ticker interval
  useEffect(() => {
    if (!isPlaying || !waves.length) return;

    timerRef.current = setInterval(() => {
      setRevealedWaveIdx((prev) => {
        if (prev >= waves.length - 1) {
          setIsPlaying(false);
          return waves.length - 1;
        }
        return prev + 1;
      });
    }, speedMs);

    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
    };
  }, [isPlaying, speedMs, waves.length]);

  const stateByAbbr = useMemo(() => {
    const map: Record<string, StateResult> = {};
    sim?.states.forEach((s) => {
      map[s.state_abbr] = s;
    });
    return map;
  }, [sim]);

  const revealedTimes = useMemo(() => {
    const set = new Set<string>();
    for (let i = 0; i <= revealedWaveIdx && i < waves.length; i++) {
      set.add(waves[i].time);
    }
    return set;
  }, [revealedWaveIdx, waves]);

  // Live tally based ONLY on waves revealed so far
  const liveTally = useMemo(() => {
    let dem = 0;
    let rep = 0;
    let called = 0;
    const recentCalls: StateResult[] = [];

    sim?.states.forEach((s) => {
      if (revealedTimes.has(s.poll_close_et)) {
        called += 1;
        if (s.winner === "DEM") dem += s.ev;
        else rep += s.ev;
        recentCalls.push(s);
      }
    });

    // Show newest wave first, largest EV states first
    recentCalls.sort((a, b) => {
      const idxA = waves.findIndex((w) => w.time === a.poll_close_et);
      const idxB = waves.findIndex((w) => w.time === b.poll_close_et);
      if (idxA !== idxB) return idxB - idxA;
      return b.ev - a.ev;
    });

    const winner = dem >= 270 ? "DEM" : rep >= 270 ? "REP" : null;
    return { dem, rep, called, remaining: 538 - dem - rep, winner, recentCalls };
  }, [sim, revealedTimes, waves]);

  const demList = candidates.filter((c) => c.party === "DEM");
  const repList = candidates.filter((c) => c.party === "REP");
  const activeState = stateByAbbr[hoveredAbbr || selectedAbbr];
  const currentClock =
    revealedWaveIdx < 0
      ? "6:30 PM ET — Polls Open"
      : revealedWaveIdx >= waves.length - 1
      ? "FINAL PROJECTION — All 51 Called"
      : `${waves[revealedWaveIdx]?.label} Wave`;

  const totalDemSpend = Object.values(demDonors).reduce((a, b) => a + b, 0);
  const totalRepSpend = Object.values(repDonors).reduce((a, b) => a + b, 0);

  function startElectionNight() {
    setRevealedWaveIdx(-1);
    setIsPlaying(true);
  }

  return (
    <div className="max-w-[1440px] mx-auto px-4 py-5 space-y-5">
      {/* Broadcast Header */}
      <header className="flex flex-col md:flex-row md:items-center md:justify-between gap-4 border-b border-slate-800 pb-4">
        <div>
          <div className="flex items-center gap-2 text-xs font-bold tracking-widest uppercase text-red-400">
            <Radio className={`w-4 h-4 ${isPlaying ? "animate-pulse" : ""}`} />
            <span>Decision Desk • Neo4j Heterogeneous GNN</span>
          </div>
          <h1 className="text-2xl md:text-3xl font-black tracking-tight text-white">
            ELECTION NIGHT IN AMERICA
          </h1>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            onClick={startElectionNight}
            className="flex items-center gap-2 bg-red-600 hover:bg-red-500 text-white font-bold px-4 py-2 rounded-lg text-sm transition cursor-pointer"
          >
            <Play className="w-4 h-4 fill-current" />
            Start Election Night
          </button>
          <button
            onClick={() => setIsPlaying((p) => !p)}
            disabled={revealedWaveIdx >= waves.length - 1 && !isPlaying}
            className="flex items-center gap-1.5 bg-slate-800 hover:bg-slate-700 disabled:opacity-40 text-slate-100 font-semibold px-3 py-2 rounded-lg text-sm transition cursor-pointer"
          >
            {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
            {isPlaying ? "Pause" : "Resume"}
          </button>
          <button
            onClick={() => {
              setIsPlaying(false);
              setRevealedWaveIdx(waves.length - 1);
            }}
            className="flex items-center gap-1.5 bg-slate-800 hover:bg-slate-700 text-slate-100 font-semibold px-3 py-2 rounded-lg text-sm transition cursor-pointer"
          >
            <Zap className="w-4 h-4 text-amber-400" />
            Instant Map
          </button>
          <button
            onClick={() => {
              setIsPlaying(false);
              setRevealedWaveIdx(-1);
            }}
            className="flex items-center gap-1.5 bg-slate-800 hover:bg-slate-700 text-slate-100 font-semibold px-3 py-2 rounded-lg text-sm transition cursor-pointer"
          >
            <RotateCcw className="w-4 h-4" />
            Reset
          </button>
          <select
            value={speedMs}
            onChange={(e) => setSpeedMs(Number(e.target.value))}
            className="bg-slate-900 border border-slate-700 text-slate-200 text-sm rounded-lg px-2.5 py-2"
          >
            <option value={2000}>1x Pace</option>
            <option value={1200}>2x Pace</option>
            <option value={600}>Fast</option>
          </select>
        </div>
      </header>

      {error && (
        <div className="bg-red-950/70 border border-red-700 text-red-200 px-4 py-3 rounded-xl text-sm">
          {error}
        </div>
      )}

      {/* Projected Winner Banner */}
      {liveTally.winner && (
        <div
          className={`flex items-center justify-between px-5 py-3 rounded-xl border font-bold ${
            liveTally.winner === "DEM"
              ? "bg-blue-950/80 border-blue-500 text-blue-100"
              : "bg-red-950/80 border-red-500 text-red-100"
          }`}
        >
          <div className="flex items-center gap-3">
            <Trophy className="w-5 h-5 text-amber-400" />
            <span className="uppercase tracking-wider text-xs bg-amber-400 text-slate-950 px-2 py-0.5 rounded font-black">
              Projected Winner
            </span>
            <span className="text-lg">
              {liveTally.winner === "DEM" ? demCandidate : repCandidate} wins the Presidency (
              {liveTally.winner === "DEM" ? liveTally.dem : liveTally.rep} EV)
            </span>
          </div>
          <span className="text-xs opacity-80 hidden sm:inline">270 Electoral Votes Required</span>
        </div>
      )}

      {/* 270-to-Win Scoreboard */}
      <section className="bg-slate-900 border border-slate-800 rounded-2xl p-4 space-y-3">
        <div className="grid grid-cols-1 md:grid-cols-3 items-center gap-4">
          {/* Dem Side */}
          <div className="flex items-center justify-between md:justify-start gap-4">
            <div>
              <label className="block text-[11px] uppercase tracking-wider text-blue-400 font-bold mb-1">
                Democratic Nominee
              </label>
              <select
                value={demCandidate}
                onChange={(e) => setDemCandidate(e.target.value)}
                className="bg-slate-950 border border-blue-800 text-white font-bold rounded-lg px-3 py-1.5 text-sm"
              >
                {demList.map((c) => (
                  <option key={c.name} value={c.name}>
                    {c.name} ({c.home_state})
                  </option>
                ))}
              </select>
            </div>
            <div className="text-right md:text-left">
              <div className="text-4xl font-black text-blue-400 tabular-nums leading-none">
                {liveTally.dem}
              </div>
              <div className="text-xs text-slate-400">EVs • ${totalDemSpend}M</div>
            </div>
          </div>

          {/* Center Clock */}
          <div className="text-center">
            <div className="inline-block bg-slate-950 border border-slate-700 px-3 py-1 rounded-full text-xs font-bold text-amber-300 tracking-wide">
              {currentClock}
            </div>
            <div className="text-xs text-slate-400 mt-1">
              {liveTally.called} / 51 Jurisdictions Called • {liveTally.remaining} EV Remaining
            </div>
          </div>

          {/* Rep Side */}
          <div className="flex items-center justify-between md:justify-end gap-4">
            <div className="text-left md:text-right">
              <div className="text-4xl font-black text-red-400 tabular-nums leading-none">
                {liveTally.rep}
              </div>
              <div className="text-xs text-slate-400">EVs • ${totalRepSpend}M</div>
            </div>
            <div>
              <label className="block text-[11px] uppercase tracking-wider text-red-400 font-bold mb-1 md:text-right">
                Republican Nominee
              </label>
              <select
                value={repCandidate}
                onChange={(e) => setRepCandidate(e.target.value)}
                className="bg-slate-950 border border-red-800 text-white font-bold rounded-lg px-3 py-1.5 text-sm"
              >
                {repList.map((c) => (
                  <option key={c.name} value={c.name}>
                    {c.name} ({c.home_state})
                  </option>
                ))}
              </select>
            </div>
          </div>
        </div>

        {/* 538 EV Bar with 270 Marker */}
        <div className="relative h-6 bg-slate-800 rounded-full overflow-hidden flex">
          <div
            className="bg-blue-600 h-full transition-all duration-500"
            style={{ width: `${(liveTally.dem / 538) * 100}%` }}
          />
          <div className="flex-1 bg-slate-800" />
          <div
            className="bg-red-600 h-full transition-all duration-500"
            style={{ width: `${(liveTally.rep / 538) * 100}%` }}
          />
          {/* 270 threshold needle */}
          <div
            className="absolute top-0 bottom-0 w-0.5 bg-amber-300 z-10"
            style={{ left: `${(270 / 538) * 100}%` }}
            title="270 EV to Win"
          />
        </div>
        <div className="flex justify-between text-[11px] text-slate-400 font-semibold">
          <span>0</span>
          <span className="text-amber-300">270 TO WIN</span>
          <span>538</span>
        </div>
      </section>

      {/* Main Grid: Interactive US Map + Live State Inspector & Call Ticker */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Map Column */}
        <div className="lg:col-span-8 bg-slate-900 border border-slate-800 rounded-2xl p-4 relative">
          {loading ? (
            <div className="h-[460px] flex items-center justify-center text-slate-400">
              Loading 538-EV GNN Simulation...
            </div>
          ) : (
            <>
              <svg viewBox="0 0 975 610" className="w-full h-auto select-none">
                {mapPaths.map(({ abbr, d }) => {
                  const st = stateByAbbr[abbr];
                  const isRev = st ? revealedTimes.has(st.poll_close_et) : false;
                  const isSel = selectedAbbr === abbr || hoveredAbbr === abbr;
                  return (
                    <path
                      key={abbr}
                      d={d}
                      fill={getStateFill(st, isRev)}
                      stroke={isSel ? "#fbbf24" : "#0f172a"}
                      strokeWidth={isSel ? 2.5 : 1}
                      className="transition-colors duration-500 cursor-pointer"
                      onMouseEnter={() => setHoveredAbbr(abbr)}
                      onMouseLeave={() => setHoveredAbbr(null)}
                      onClick={() => setSelectedAbbr(abbr)}
                    />
                  );
                })}
              </svg>

              {/* Clickable DC Callout Badge + Legend */}
              <div className="flex flex-wrap items-center justify-between gap-3 mt-2 pt-3 border-t border-slate-800 text-xs">
                <button
                  onClick={() => setSelectedAbbr("DC")}
                  onMouseEnter={() => setHoveredAbbr("DC")}
                  onMouseLeave={() => setHoveredAbbr(null)}
                  className="flex items-center gap-2 px-3 py-1.5 rounded-lg border border-slate-700 bg-slate-950 hover:border-amber-400 transition cursor-pointer"
                >
                  <span
                    className="w-3 h-3 rounded-sm"
                    style={{
                      backgroundColor: getStateFill(
                        stateByAbbr["DC"],
                        stateByAbbr["DC"]
                          ? revealedTimes.has(stateByAbbr["DC"].poll_close_et)
                          : false
                      ),
                    }}
                  />
                  <span className="font-bold text-white">DC (3 EV)</span>
                </button>

                <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-400">
                  <span className="flex items-center gap-1"><i className="w-3 h-3 rounded-sm bg-[#1d4ed8]" />Safe D</span>
                  <span className="flex items-center gap-1"><i className="w-3 h-3 rounded-sm bg-[#3b82f6]" />Lean D</span>
                  <span className="flex items-center gap-1"><i className="w-3 h-3 rounded-sm bg-[#93c5fd]" />Tilt D</span>
                  <span className="flex items-center gap-1"><i className="w-3 h-3 rounded-sm bg-[#1e293b] border border-slate-600" />Uncalled</span>
                  <span className="flex items-center gap-1"><i className="w-3 h-3 rounded-sm bg-[#fca5a5]" />Tilt R</span>
                  <span className="flex items-center gap-1"><i className="w-3 h-3 rounded-sm bg-[#ef4444]" />Lean R</span>
                  <span className="flex items-center gap-1"><i className="w-3 h-3 rounded-sm bg-[#991b1b]" />Safe R</span>
                </div>
              </div>
            </>
          )}
        </div>

        {/* Right Sidebar: Selected State Breakdown + Live Call Feed */}
        <div className="lg:col-span-4 flex flex-col gap-4">
          {/* State Breakdown Card */}
          <div className="bg-slate-900 border border-slate-800 rounded-2xl p-4">
            {activeState ? (
              <div className="space-y-3">
                <div className="flex items-start justify-between">
                  <div>
                    <div className="text-xs uppercase tracking-wider text-slate-400 font-bold">
                      {activeState.poll_close_label} Wave
                    </div>
                    <h2 className="text-xl font-black text-white">
                      {activeState.name} ({activeState.ev} EV)
                    </h2>
                  </div>
                  <span
                    className={`text-xs font-black px-2.5 py-1 rounded-full ${
                      activeState.winner === "DEM"
                        ? "bg-blue-600/30 text-blue-300 border border-blue-500/40"
                        : "bg-red-600/30 text-red-300 border border-red-500/40"
                    }`}
                  >
                    {activeState.rating}
                  </span>
                </div>

                {/* Vote Share Bars */}
                <div className="space-y-1.5 text-sm">
                  <div className="flex justify-between font-bold text-blue-400">
                    <span>{demCandidate} (D)</span>
                    <span>{activeState.dem_pct.toFixed(1)}%</span>
                  </div>
                  <div className="h-2.5 bg-slate-800 rounded-full overflow-hidden">
                    <div
                      className="h-full bg-blue-500"
                      style={{ width: `${activeState.dem_pct}%` }}
                    />
                  </div>
                  <div className="flex justify-between font-bold text-red-400 pt-1">
                    <span>{repCandidate} (R)</span>
                    <span>{activeState.rep_pct.toFixed(1)}%</span>
                  </div>
                  <div className="h-2.5 bg-slate-800 rounded-full overflow-hidden">
                    <div
                      className="h-full bg-red-500"
                      style={{ width: `${activeState.rep_pct}%` }}
                    />
                  </div>
                </div>

                {/* GNN vs Donor Attribution */}
                <div className="grid grid-cols-3 gap-2 pt-2 border-t border-slate-800 text-center text-xs">
                  <div className="bg-slate-950 rounded-lg p-2">
                    <div className="text-slate-400">GNN Base</div>
                    <div className="font-bold text-white">
                      {activeState.gnn_base_margin >= 0 ? "D+" : "R+"}
                      {Math.abs(activeState.gnn_base_margin).toFixed(1)}
                    </div>
                  </div>
                  <div className="bg-slate-950 rounded-lg p-2">
                    <div className="text-slate-400">Donor Shift</div>
                    <div className="font-bold text-amber-300">
                      {activeState.donor_shift >= 0 ? "D+" : "R+"}
                      {Math.abs(activeState.donor_shift).toFixed(1)}
                    </div>
                  </div>
                  <div className="bg-slate-950 rounded-lg p-2">
                    <div className="text-slate-400">Final Margin</div>
                    <div className="font-bold text-white">
                      {activeState.margin >= 0 ? "D+" : "R+"}
                      {Math.abs(activeState.margin).toFixed(1)}
                    </div>
                  </div>
                </div>

                {/* Top Neo4j Donor Coalitions in this State */}
                {activeState.top_donors.length > 0 && (
                  <div className="pt-2 border-t border-slate-800">
                    <div className="text-[11px] uppercase tracking-wider text-slate-400 font-bold mb-1.5 flex items-center gap-1">
                      <Info className="w-3.5 h-3.5" /> Key Neo4j Donor Coalitions
                    </div>
                    <div className="space-y-1">
                      {activeState.top_donors.map((d) => (
                        <div key={d.slug} className="flex justify-between text-xs">
                          <span className="text-slate-300">
                            {d.name} {d.targeted && <span className="text-amber-400">★</span>}
                          </span>
                          <span
                            className={`font-bold ${
                              d.impact >= 0 ? "text-blue-400" : "text-red-400"
                            }`}
                          >
                            {d.impact >= 0 ? `D+${d.impact.toFixed(2)}` : `R+${Math.abs(d.impact).toFixed(2)}`}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <div className="text-sm text-slate-400">Click any state to inspect GNN projections.</div>
            )}
          </div>

          {/* Live Decision Desk Call Feed */}
          <div className="bg-slate-900 border border-slate-800 rounded-2xl p-4 flex-1 flex flex-col max-h-[300px]">
            <h3 className="text-xs uppercase tracking-wider font-bold text-slate-400 mb-2">
              Live Race Calls ({liveTally.called}/51)
            </h3>
            <div className="overflow-y-auto space-y-1.5 pr-1 flex-1">
              {liveTally.recentCalls.length === 0 ? (
                <div className="text-xs text-slate-500 py-8 text-center">
                  Waiting for 7:00 PM ET poll closings...
                </div>
              ) : (
                liveTally.recentCalls.map((s) => (
                  <button
                    key={s.state_abbr}
                    onClick={() => setSelectedAbbr(s.state_abbr)}
                    className="w-full flex items-center justify-between bg-slate-950 hover:bg-slate-800/80 px-3 py-1.5 rounded-lg text-xs transition cursor-pointer"
                  >
                    <div className="flex items-center gap-2">
                      <span
                        className={`w-2 h-2 rounded-full ${
                          s.winner === "DEM" ? "bg-blue-500" : "bg-red-500"
                        }`}
                      />
                      <span className="font-bold text-white">{s.name}</span>
                      <span className="text-slate-400">({s.ev})</span>
                    </div>
                    <div className="flex items-center gap-2">
                      <span
                        className={`font-bold ${
                          s.winner === "DEM" ? "text-blue-400" : "text-red-400"
                        }`}
                      >
                        {s.margin >= 0 ? "D+" : "R+"}
                        {Math.abs(s.margin).toFixed(1)}
                      </span>
                      <span className="text-[10px] text-slate-500">{s.poll_close_et}</span>
                    </div>
                  </button>
                ))
              )}
            </div>
          </div>
        </div>
      </div>

      {/* Multi-Donor Fundraising War Room (All 6 Neo4j Donor Coalitions) */}
      <section className="bg-slate-900 border border-slate-800 rounded-2xl p-5 space-y-4">
        <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4 border-b border-slate-800 pb-4">
          <div>
            <h2 className="text-lg font-black text-white flex items-center gap-2">
              <DollarSign className="w-5 h-5 text-emerald-400" />
              Multi-Donor Fundraising War Room
            </h2>
            <p className="text-xs text-slate-400">
              Each coalition targets specific battleground states via Neo4j INFLUENCES edges.
            </p>
          </div>

          {/* National Political Environment Slider */}
          <div className="bg-slate-950 border border-slate-800 rounded-xl px-4 py-2.5 min-w-[260px]">
            <div className="flex justify-between text-xs font-bold mb-1">
              <span className="text-slate-400">National Environment</span>
              <span
                className={
                  nationalEnv > 0
                    ? "text-blue-400"
                    : nationalEnv < 0
                    ? "text-red-400"
                    : "text-slate-300"
                }
              >
                {nationalEnv === 0
                  ? "Neutral (Even)"
                  : nationalEnv > 0
                  ? `D+${nationalEnv.toFixed(1)}`
                  : `R+${Math.abs(nationalEnv).toFixed(1)}`}
              </span>
            </div>
            <input
              type="range"
              min={-6}
              max={6}
              step={0.5}
              value={nationalEnv}
              onChange={(e) => setNationalEnv(Number(e.target.value))}
              className="w-full accent-amber-400"
            />
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {donors.map((d) => (
            <div
              key={d.slug}
              className="bg-slate-950 border border-slate-800 rounded-xl p-3.5 space-y-2.5"
            >
              <div>
                <div className="text-sm font-bold text-white">{d.name}</div>
                <div className="text-[11px] text-slate-400">
                  High leverage: {d.target_states.join(", ")}
                </div>
              </div>

              <div className="space-y-1">
                <div className="flex justify-between text-xs">
                  <span className="text-blue-400 font-semibold">DEM Spending</span>
                  <span className="font-mono text-slate-200">${demDonors[d.slug] ?? 60}M</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={250}
                  step={5}
                  value={demDonors[d.slug] ?? 60}
                  onChange={(e) =>
                    setDemDonors((prev) => ({ ...prev, [d.slug]: Number(e.target.value) }))
                  }
                  className="w-full accent-blue-500"
                />
              </div>

              <div className="space-y-1">
                <div className="flex justify-between text-xs">
                  <span className="text-red-400 font-semibold">REP Spending</span>
                  <span className="font-mono text-slate-200">${repDonors[d.slug] ?? 60}M</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={250}
                  step={5}
                  value={repDonors[d.slug] ?? 60}
                  onChange={(e) =>
                    setRepDonors((prev) => ({ ...prev, [d.slug]: Number(e.target.value) }))
                  }
                  className="w-full accent-red-500"
                />
              </div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}