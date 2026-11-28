"""
Automated College Football (FBS) & Men's College Basketball (D-I) Power Rankings Builder
=======================================================================================
Pulls live completed games from CollegeFootballData (CFBD) and CollegeBasketballData (CBBD)
using a single free API key, computes Regularized SRS + Margin-Adjusted Elo power rankings
and conference rankings, and writes a sleek, self-contained interactive `index.html`
dashboard ready for GitHub Pages.

Usage:
    # Live run (requires CBBD_API_KEY environment variable):
    export CBBD_API_KEY="your-free-key"
    python update_rankings.py

    # Offline demo run (verifies HTML build without network/key):
    python update_rankings.py --demo
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

CFBD_BASE = "https://api.collegefootballdata.com"
CBBD_BASE = "https://api.collegebasketballdata.com"

CFB_YEAR = 2026
CBB_PRIOR_SEASON = 2026
CBB_CURRENT_SEASON = 2027


def api_get(base_url: str, endpoint: str, api_key: str, params: dict | None = None) -> list | dict:
    headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}
    resp = requests.get(f"{base_url}{endpoint}", headers=headers, params=params or {}, timeout=45)
    if resp.status_code == 401:
        raise PermissionError(f"401 Unauthorized on {base_url}{endpoint} — verify CBBD_API_KEY secret.")
    resp.raise_for_status()
    return resp.json()


def get_any(d: dict, keys: list[str], default=None):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def compute_power_rankings(
    games_df: pd.DataFrame,
    hca_pts: float,
    margin_cap: float,
    elo_hca: float = 65.0,
    ridge_lambda: float = 2.0,
    prior_srs: dict[str, float] | None = None,
    prior_weight: float = 0.0,
    min_games: int = 1,
) -> pd.DataFrame:
    """Compute Regularized SRS (65%) + Margin-Adjusted Elo (35%) composite rankings."""
    df = games_df.sort_values("game_date").reset_index(drop=True).copy()
    teams = sorted(set(df["home_team"]).union(set(df["away_team"])))
    idx_map = {t: i for i, t in enumerate(teams)}
    n = len(teams)

    xtx = np.zeros((n, n), dtype=float)
    xty = np.zeros(n, dtype=float)

    wins = {t: 0 for t in teams}
    losses = {t: 0 for t in teams}
    margins = {t: [] for t in teams}
    opps = {t: [] for t in teams}
    confs: dict[str, str] = {}
    elo = {t: 1500.0 + (12.0 * prior_srs.get(t, 0.0) if prior_srs else 0.0) for t in teams}

    for _, row in df.iterrows():
        h = row["home_team"]
        a = row["away_team"]
        i, j = idx_map[h], idx_map[a]
        neutral = int(row["neutral_site"])
        raw_margin = float(row["home_score"] - row["away_score"])

        if row.get("home_conf"):
            confs[h] = str(row["home_conf"])
        if row.get("away_conf"):
            confs[a] = str(row["away_conf"])

        if raw_margin > 0:
            wins[h] += 1
            losses[a] += 1
        elif raw_margin < 0:
            wins[a] += 1
            losses[h] += 1

        margins[h].append(raw_margin)
        margins[a].append(-raw_margin)
        opps[h].append(a)
        opps[a].append(h)

        adj_m = raw_margin - (0.0 if neutral else hca_pts)
        capped_m = float(np.clip(adj_m, -margin_cap, margin_cap))

        xtx[i, i] += 1.0
        xtx[j, j] += 1.0
        xtx[i, j] -= 1.0
        xtx[j, i] -= 1.0
        xty[i] += capped_m
        xty[j] -= capped_m

        elo_gap = (elo[h] + (0.0 if neutral else elo_hca)) - elo[a]
        exp_h = 1.0 / (1.0 + 10.0 ** (-elo_gap / 400.0))
        act_h = 1.0 if raw_margin > 0 else (0.5 if raw_margin == 0 else 0.0)
        mov = np.log(abs(raw_margin) + 1.0) * (2.2 / ((abs(elo_gap) * 0.001) + 2.2))
        delta = 20.0 * mov * (act_h - exp_h)
        elo[h] += delta
        elo[a] -= delta

    for t, idx in idx_map.items():
        p_val = prior_srs.get(t, 0.0) if prior_srs else 0.0
        xtx[idx, idx] += ridge_lambda + prior_weight
        xty[idx] += prior_weight * p_val

    srs_vec = np.linalg.solve(xtx, xty)
    srs_vec -= np.mean(srs_vec)
    srs_map = {t: float(srs_vec[idx_map[t]]) for t in teams}

    rows = []
    for t in teams:
        gp = wins[t] + losses[t]
        if gp < min_games:
            continue
        sos = float(np.mean([srs_map[o] for o in opps[t]])) if opps[t] else 0.0
        avg_m = float(np.mean(margins[t])) if margins[t] else 0.0
        rows.append(
            {
                "Team": t,
                "Conf": confs.get(t, "Independent") or "Independent",
                "Games": gp,
                "Record": f"{wins[t]}-{losses[t]}",
                "SRS": srs_map[t],
                "SOS": sos,
                "Elo": elo[t],
                "Avg_Margin": avg_m,
            }
        )

    out = pd.DataFrame(rows)
    elo_std = out["Elo"].std() or 1.0
    srs_std = out["SRS"].std() or 1.0
    elo_pts = ((out["Elo"] - out["Elo"].mean()) / elo_std) * srs_std
    out["Power_Rating"] = 0.65 * out["SRS"] + 0.35 * elo_pts

    out = out.sort_values("Power_Rating", ascending=False).reset_index(drop=True)
    out.insert(0, "Rank", np.arange(1, len(out) + 1))

    for col in ["Power_Rating", "SRS", "SOS", "Avg_Margin"]:
        out[col] = out[col].round(2)
    out["Elo"] = out["Elo"].round(1)
    return out


def rank_conferences(rankings_df: pd.DataFrame, min_teams: int = 3) -> pd.DataFrame:
    df = rankings_df.copy()
    df["Conf"] = df["Conf"].replace("", "Independent").fillna("Independent")
    rows = []
    for conf, grp in df.groupby("Conf"):
        if len(grp) < min_teams:
            continue
        top = grp.sort_values("Power_Rating", ascending=False).iloc[0]
        rows.append(
            {
                "Conference": conf,
                "Teams": int(len(grp)),
                "Avg_Power": round(float(grp["Power_Rating"].mean()), 2),
                "Median_Power": round(float(grp["Power_Rating"].median()), 2),
                "Top25_Count": int((grp["Rank"] <= 25).sum()),
                "Top_Team": f"{top['Team']} (#{int(top['Rank'])})",
            }
        )
    out = pd.DataFrame(rows).sort_values("Avg_Power", ascending=False).reset_index(drop=True)
    out.insert(0, "Conf_Rank", np.arange(1, len(out) + 1))
    return out


def fetch_cfb_rankings(api_key: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = api_get(CFBD_BASE, "/games", api_key, {"year": CFB_YEAR, "classification": "fbs", "seasonType": "both"})
    rows = []
    fbs_teams = set()
    for g in raw:
        h_pts = get_any(g, ["homePoints", "home_points"])
        a_pts = get_any(g, ["awayPoints", "away_points"])
        if h_pts is None or a_pts is None:
            continue
        h_team = str(get_any(g, ["homeTeam", "home_team"]))
        a_team = str(get_any(g, ["awayTeam", "away_team"]))
        if str(get_any(g, ["homeClassification", "home_classification"], "")).lower() == "fbs":
            fbs_teams.add(h_team)
        if str(get_any(g, ["awayClassification", "away_classification"], "")).lower() == "fbs":
            fbs_teams.add(a_team)
        rows.append(
            {
                "game_date": pd.to_datetime(get_any(g, ["startDate", "start_date"])).tz_localize(None),
                "home_team": h_team,
                "away_team": a_team,
                "home_conf": str(get_any(g, ["homeConference", "home_conference"], "")),
                "away_conf": str(get_any(g, ["awayConference", "away_conference"], "")),
                "neutral_site": int(bool(get_any(g, ["neutralSite", "neutral_site"], False))),
                "home_score": float(h_pts),
                "away_score": float(a_pts),
            }
        )

    all_ranks = compute_power_rankings(pd.DataFrame(rows), hca_pts=2.5, margin_cap=28.0, ridge_lambda=1.5, min_games=5)
    fbs_ranks = all_ranks[all_ranks["Team"].isin(fbs_teams)].copy().reset_index(drop=True)
    fbs_ranks["Rank"] = np.arange(1, len(fbs_ranks) + 1)
    return fbs_ranks, rank_conferences(fbs_ranks, min_teams=3)


def fetch_cbb_rankings(api_key: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    def load_season(season: int) -> pd.DataFrame:
        raw = api_get(CBBD_BASE, "/games", api_key, {"season": season})
        rows = []
        for g in raw:
            h_pts = get_any(g, ["homePoints", "homeScore"])
            a_pts = get_any(g, ["awayPoints", "awayScore"])
            if h_pts is None or a_pts is None:
                continue
            rows.append(
                {
                    "game_date": pd.to_datetime(get_any(g, ["startDate", "date"])).tz_localize(None),
                    "home_team": str(get_any(g, ["homeTeam", "home"])),
                    "away_team": str(get_any(g, ["awayTeam", "away"])),
                    "home_conf": str(get_any(g, ["homeConference"], "")),
                    "away_conf": str(get_any(g, ["awayConference"], "")),
                    "neutral_site": int(bool(get_any(g, ["neutralSite"], False))),
                    "home_score": float(h_pts),
                    "away_score": float(a_pts),
                }
            )
        return pd.DataFrame(rows)

    prior_df = load_season(CBB_PRIOR_SEASON)
    cur_df = load_season(CBB_CURRENT_SEASON)

    prior_ranks = compute_power_rankings(prior_df, hca_pts=3.0, margin_cap=22.0, ridge_lambda=2.0, min_games=10)
    prior_srs = {r["Team"]: 0.50 * r["SRS"] for _, r in prior_ranks.iterrows()}
    d1_teams = set(prior_ranks["Team"])

    all_ranks = compute_power_rankings(
        cur_df, hca_pts=3.0, margin_cap=22.0, ridge_lambda=2.5, prior_srs=prior_srs, prior_weight=3.0, min_games=3
    )
    d1_ranks = all_ranks[all_ranks["Team"].isin(d1_teams)].copy().reset_index(drop=True)
    d1_ranks["Rank"] = np.arange(1, len(d1_ranks) + 1)
    return d1_ranks, rank_conferences(d1_ranks, min_teams=5)


def make_demo_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate small synthetic CFB & CBB rankings for offline HTML testing."""
    rng = np.random.default_rng(7)
    confs = ["SEC", "Big Ten", "Big 12", "ACC", "Big East"]
    cfb_teams = [(f"CFB Team {i:02d}", confs[i % 4]) for i in range(1, 33)]
    cbb_teams = [(f"CBB Team {i:02d}", confs[i % 5]) for i in range(1, 41)]

    def sim_games(team_list, n_games, spread_sd):
        strength = {t: rng.normal(0, 11) for t, _ in team_list}
        rows = []
        for g in range(n_games):
            h, hc = team_list[rng.integers(len(team_list))]
            a, ac = team_list[rng.integers(len(team_list))]
            if h == a:
                continue
            m = strength[h] - strength[a] + 2.8 + rng.normal(0, spread_sd)
            hs = max(10, int(round(35 + m / 2)))
            as_ = max(7, int(round(35 - m / 2)))
            rows.append(
                {
                    "game_date": pd.Timestamp("2026-10-01") + pd.Timedelta(days=g % 50),
                    "home_team": h,
                    "away_team": a,
                    "home_conf": hc,
                    "away_conf": ac,
                    "neutral_site": int(rng.random() < 0.1),
                    "home_score": float(hs),
                    "away_score": float(as_),
                }
            )
        return pd.DataFrame(rows)

    cfb_r = compute_power_rankings(sim_games(cfb_teams, 260, 12.0), hca_pts=2.5, margin_cap=28.0, min_games=3)
    cbb_r = compute_power_rankings(sim_games(cbb_teams, 320, 10.5), hca_pts=3.0, margin_cap=22.0, min_games=3)
    return cfb_r, rank_conferences(cfb_r, min_teams=3), cbb_r, rank_conferences(cbb_r, min_teams=3)


def render_html(
    cfb_df: pd.DataFrame,
    cfb_conf: pd.DataFrame,
    cbb_df: pd.DataFrame,
    cbb_conf: pd.DataFrame,
    updated_label: str,
) -> str:
    payload = {
        "updated": updated_label,
        "cfb": cfb_df.to_dict(orient="records"),
        "cfb_conf": cfb_conf.to_dict(orient="records"),
        "cbb": cbb_df.to_dict(orient="records"),
        "cbb_conf": cbb_conf.to_dict(orient="records"),
    }
    data_json = json.dumps(payload, ensure_ascii=False)

    cfb_top = cfb_df.iloc[0] if not cfb_df.empty else {"Team": "—", "Record": "", "Power_Rating": 0}
    cbb_top = cbb_df.iloc[0] if not cbb_df.empty else {"Team": "—", "Record": "", "Power_Rating": 0}
    cfb_c1 = cfb_conf.iloc[0] if not cfb_conf.empty else {"Conference": "—", "Avg_Power": 0}
    cbb_c1 = cbb_conf.iloc[0] if not cbb_conf.empty else {"Conference": "—", "Avg_Power": 0}

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>College Football &amp; Basketball Power Rankings</title>
  <style>
    :root {{
      --bg: #f8fafc;
      --surface: #ffffff;
      --surface-alt: #f1f5f9;
      --text: #0f172a;
      --muted: #64748b;
      --border: #e2e8f0;
      --cfb: #2563eb;
      --cbb: #0d9488;
      --accent-soft: #eff6ff;
      --radius: 14px;
    }}
    @media (prefers-color-scheme: dark) {{
      :root {{
        --bg: #0b1120;
        --surface: #111827;
        --surface-alt: #1e293b;
        --text: #f1f5f9;
        --muted: #94a3b8;
        --border: #263244;
        --cfb: #60a5fa;
        --cbb: #2dd4bf;
        --accent-soft: #172554;
      }}
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }}
    .wrap {{ max-width: 1120px; margin: 0 auto; padding: 24px 18px 56px; }}
    header {{ display: flex; justify-content: space-between; align-items: flex-end; flex-wrap: wrap; gap: 12px; margin-bottom: 20px; }}
    h1 {{ margin: 0; font-size: 1.75rem; letter-spacing: -0.02em; }}
    .sub {{ color: var(--muted); font-size: 0.92rem; margin-top: 4px; }}
    .badge {{
      background: var(--surface);
      border: 1px solid var(--border);
      padding: 6px 12px;
      border-radius: 999px;
      font-size: 0.82rem;
      color: var(--muted);
    }}
    .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin-bottom: 22px; }}
    .kpi {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 14px 16px;
    }}
    .kpi-label {{ font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }}
    .kpi-val {{ font-size: 1.25rem; font-weight: 700; margin-top: 4px; }}
    .kpi-meta {{ font-size: 0.84rem; color: var(--muted); margin-top: 2px; }}
    .tabs {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 18px; }}
    .tab-btn {{
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text);
      padding: 9px 16px;
      border-radius: 999px;
      font-size: 0.9rem;
      font-weight: 600;
      cursor: pointer;
    }}
    .tab-btn.active {{ background: var(--cfb); color: #fff; border-color: var(--cfb); }}
    .tab-btn[data-tab="cbb"].active {{ background: var(--cbb); border-color: var(--cbb); }}
    .panel {{ display: none; }}
    .panel.active {{ display: block; }}
    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 18px;
      margin-bottom: 18px;
    }}
    .controls {{ display: flex; gap: 10px; flex-wrap: wrap; align-items: center; margin-bottom: 14px; }}
    input[type="search"], select {{
      background: var(--surface-alt);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 8px 12px;
      font-size: 0.9rem;
    }}
    input[type="search"] {{ flex: 1; min-width: 200px; }}
    .table-wrap {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
    th, td {{ padding: 10px 10px; text-align: left; border-bottom: 1px solid var(--border); white-space: nowrap; }}
    th {{ font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); cursor: pointer; }}
    td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    .bar-cell {{ width: 130px; }}
    .bar-track {{ background: var(--surface-alt); height: 8px; border-radius: 999px; overflow: hidden; }}
    .bar-fill {{ height: 100%; border-radius: 999px; }}
    .chart-row {{ display: grid; grid-template-columns: 180px 1fr 54px; align-items: center; gap: 10px; margin-bottom: 7px; font-size: 0.86rem; }}
    .chart-label {{ overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
    .sim-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin-bottom: 16px; }}
    .sim-box {{ background: var(--surface-alt); border-radius: 12px; padding: 16px; }}
    .prob-bar {{ display: flex; height: 28px; border-radius: 8px; overflow: hidden; margin: 12px 0 8px; font-size: 0.82rem; font-weight: 700; color: #fff; }}
    .prob-seg {{ display: flex; align-items: center; justify-content: center; transition: width 0.2s ease; }}
    footer {{ margin-top: 28px; text-align: center; color: var(--muted); font-size: 0.82rem; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>College Sports Power Rankings</h1>
        <div class="sub">Opponent-adjusted Regularized SRS (65%) + Margin-Adjusted Elo (35%) &middot; Updated daily at 9:00 AM ET</div>
      </div>
      <div class="badge">Last updated: {updated_label}</div>
    </header>

    <div class="kpis">
      <div class="kpi">
        <div class="kpi-label">#1 College Football (FBS)</div>
        <div class="kpi-val">{cfb_top['Team']}</div>
        <div class="kpi-meta">{cfb_top['Record']} &middot; Power {cfb_top['Power_Rating']:+.2f}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">#1 College Basketball (D-I)</div>
        <div class="kpi-val">{cbb_top['Team']}</div>
        <div class="kpi-meta">{cbb_top['Record']} &middot; Power {cbb_top['Power_Rating']:+.2f}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Top Football Conference</div>
        <div class="kpi-val">{cfb_c1['Conference']}</div>
        <div class="kpi-meta">Avg Power {cfb_c1['Avg_Power']:+.2f}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Top Basketball Conference</div>
        <div class="kpi-val">{cbb_c1['Conference']}</div>
        <div class="kpi-meta">Avg Power {cbb_c1['Avg_Power']:+.2f}</div>
      </div>
    </div>

    <div class="tabs" role="tablist">
      <button class="tab-btn active" data-tab="cfb">Football (FBS)</button>
      <button class="tab-btn" data-tab="cbb">Basketball (D-I)</button>
      <button class="tab-btn" data-tab="conf">Conference Rankings</button>
      <button class="tab-btn" data-tab="sim">Matchup Simulator</button>
    </div>

    <section id="panel-cfb" class="panel active">
      <div class="card">
        <h3 style="margin-top:0;">2026 College Football Top 25</h3>
        <div id="chart-cfb"></div>
      </div>
      <div class="card">
        <div class="controls">
          <input id="search-cfb" type="search" placeholder="Search FBS team..." />
          <select id="conf-cfb"><option value="">All Conferences</option></select>
          <select id="limit-cfb"><option value="25">Top 25</option><option value="50">Top 50</option><option value="999">All Teams</option></select>
        </div>
        <div class="table-wrap"><table id="table-cfb"></table></div>
      </div>
    </section>

    <section id="panel-cbb" class="panel">
      <div class="card">
        <h3 style="margin-top:0;">2026–27 Men's College Basketball Top 25</h3>
        <div id="chart-cbb"></div>
      </div>
      <div class="card">
        <div class="controls">
          <input id="search-cbb" type="search" placeholder="Search D-I team..." />
          <select id="conf-cbb"><option value="">All Conferences</option></select>
          <select id="limit-cbb"><option value="25">Top 25</option><option value="68">Top 68 (Tourney Field)</option><option value="999">All Teams</option></select>
        </div>
        <div class="table-wrap"><table id="table-cbb"></table></div>
      </div>
    </section>

    <section id="panel-conf" class="panel">
      <div class="card">
        <h3 style="margin-top:0;">Football Conference Power Rankings</h3>
        <div class="table-wrap"><table id="table-cfb-conf"></table></div>
      </div>
      <div class="card">
        <h3 style="margin-top:0;">Basketball Conference Power Rankings</h3>
        <div class="table-wrap"><table id="table-cbb-conf"></table></div>
      </div>
    </section>

    <section id="panel-sim" class="panel">
      <div class="card">
        <h3 style="margin-top:0;">Head-to-Head Matchup Simulator</h3>
        <div class="sim-grid">
          <select id="sim-sport">
            <option value="cfb">College Football (FBS)</option>
            <option value="cbb">College Basketball (D-I)</option>
          </select>
          <select id="sim-home"></select>
          <select id="sim-away"></select>
          <select id="sim-venue">
            <option value="home">Home Team Hosts</option>
            <option value="neutral">Neutral Site</option>
          </select>
        </div>
        <div id="sim-output" class="sim-box"></div>
      </div>
    </section>

    <footer>
      Data powered by CollegeFootballData.com &amp; CollegeBasketballData.com &middot; Built automatically via GitHub Actions
    </footer>
  </div>

  <script>
    const DATA = {data_json};

    function erf(x) {{
      const s = x < 0 ? -1 : 1, a = Math.abs(x);
      const t = 1 / (1 + 0.3275911 * a);
      const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a);
      return s * y;
    }}
    function normCdf(z) {{ return 0.5 * (1 + erf(z / Math.SQRT2)); }}
    function fmtSigned(v) {{ return (v >= 0 ? "+" : "") + Number(v).toFixed(2); }}

    function renderBarChart(containerId, rows, colorVar) {{
      const top = rows.slice(0, 25);
      const maxVal = Math.max(...top.map(r => Math.max(0.1, r.Power_Rating)), 1);
      document.getElementById(containerId).innerHTML = top.map(r => {{
        const pct = Math.max(2, (Math.max(0, r.Power_Rating) / maxVal) * 100);
        return `<div class="chart-row">
          <div class="chart-label">#${{r.Rank}} <strong>${{r.Team}}</strong> <span style="color:var(--muted)">(${{r.Record}})</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:${{pct.toFixed(1)}}%;background:${{colorVar}};"></div></div>
          <div style="text-align:right;font-variant-numeric:tabular-nums;">${{fmtSigned(r.Power_Rating)}}</div>
        </div>`;
      }}).join("");
    }}

    function renderTeamTable(sport, colorVar) {{
      const rows = DATA[sport];
      const q = document.getElementById(`search-${{sport}}`).value.trim().toLowerCase();
      const conf = document.getElementById(`conf-${{sport}}`).value;
      const limit = parseInt(document.getElementById(`limit-${{sport}}`).value, 10);

      const filtered = rows.filter(r =>
        (!q || r.Team.toLowerCase().includes(q) || r.Conf.toLowerCase().includes(q)) &&
        (!conf || r.Conf === conf)
      ).slice(0, limit);

      const maxP = Math.max(...rows.map(r => r.Power_Rating), 1);
      const minP = Math.min(...rows.map(r => r.Power_Rating), 0);

      const head = `<thead><tr>
        <th>Rank</th><th>Team</th><th>Conf</th><th>Record</th>
        <th class="num">Power</th><th class="bar-cell">Strength</th>
        <th class="num">SRS</th><th class="num">SOS</th><th class="num">Elo</th><th class="num">Avg Margin</th>
      </tr></thead>`;
      const body = filtered.map(r => {{
        const pct = ((r.Power_Rating - minP) / (maxP - minP || 1)) * 100;
        return `<tr>
          <td><strong>#${{r.Rank}}</strong></td>
          <td><strong>${{r.Team}}</strong></td>
          <td style="color:var(--muted)">${{r.Conf}}</td>
          <td>${{r.Record}}</td>
          <td class="num"><strong>${{fmtSigned(r.Power_Rating)}}</strong></td>
          <td class="bar-cell"><div class="bar-track"><div class="bar-fill" style="width:${{pct.toFixed(1)}}%;background:${{colorVar}};"></div></div></td>
          <td class="num">${{fmtSigned(r.SRS)}}</td>
          <td class="num">${{fmtSigned(r.SOS)}}</td>
          <td class="num">${{Number(r.Elo).toFixed(1)}}</td>
          <td class="num">${{fmtSigned(r.Avg_Margin)}}</td>
        </tr>`;
      }}).join("");
      document.getElementById(`table-${{sport}}`).innerHTML = head + `<tbody>${{body}}</tbody>`;
    }}

    function renderConfTable(tableId, rows) {{
      const head = `<thead><tr>
        <th>Rank</th><th>Conference</th><th class="num">Teams</th>
        <th class="num">Avg Power</th><th class="num">Median Power</th>
        <th class="num">Top 25 Teams</th><th>Top Team</th>
      </tr></thead>`;
      const body = rows.map(r => `<tr>
        <td><strong>#${{r.Conf_Rank}}</strong></td>
        <td><strong>${{r.Conference}}</strong></td>
        <td class="num">${{r.Teams}}</td>
        <td class="num"><strong>${{fmtSigned(r.Avg_Power)}}</strong></td>
        <td class="num">${{fmtSigned(r.Median_Power)}}</td>
        <td class="num">${{r.Top25_Count}}</td>
        <td>${{r.Top_Team}}</td>
      </tr>`).join("");
      document.getElementById(tableId).innerHTML = head + `<tbody>${{body}}</tbody>`;
    }}

    function populateConfDropdown(sport) {{
      const sel = document.getElementById(`conf-${{sport}}`);
      const confs = [...new Set(DATA[sport].map(r => r.Conf))].sort();
      confs.forEach(c => {{
        const opt = document.createElement("option");
        opt.value = c; opt.textContent = c;
        sel.appendChild(opt);
      }});
    }}

    function populateSimTeams() {{
      const sport = document.getElementById("sim-sport").value;
      const rows = DATA[sport];
      const hSel = document.getElementById("sim-home");
      const aSel = document.getElementById("sim-away");
      const opts = rows.map(r => `<option value="${{r.Team}}">#${{r.Rank}} ${{r.Team}} (${{r.Record}})</option>`).join("");
      hSel.innerHTML = opts;
      aSel.innerHTML = opts;
      if (rows.length > 1) aSel.selectedIndex = 1;
      updateSim();
    }}

    function updateSim() {{
      const sport = document.getElementById("sim-sport").value;
      const hName = document.getElementById("sim-home").value;
      const aName = document.getElementById("sim-away").value;
      const neutral = document.getElementById("sim-venue").value === "neutral";
      const h = DATA[sport].find(r => r.Team === hName);
      const a = DATA[sport].find(r => r.Team === aName);
      if (!h || !a) return;

      const hca = neutral ? 0 : (sport === "cfb" ? 2.5 : 3.0);
      const sigma = sport === "cfb" ? 13.5 : 11.2;
      const margin = (h.Power_Rating - a.Power_Rating) + hca;
      const hProb = normCdf(margin / sigma) * 100;
      const aProb = 100 - hProb;
      const fav = margin >= 0 ? `${{h.Team}} by ${{Math.abs(margin).toFixed(1)}}` : `${{a.Team}} by ${{Math.abs(margin).toFixed(1)}}`;

      document.getElementById("sim-output").innerHTML = `
        <div style="font-size:1.1rem;font-weight:700;">Projected Winner: ${{fav}} pts (${{neutral ? "Neutral Site" : "at " + h.Team}})</div>
        <div class="prob-bar">
          <div class="prob-seg" style="width:${{hProb.toFixed(1)}}%;background:var(--cfb);">${{h.Team}} ${{hProb.toFixed(1)}}%</div>
          <div class="prob-seg" style="width:${{aProb.toFixed(1)}}%;background:var(--cbb);">${{a.Team}} ${{aProb.toFixed(1)}}%</div>
        </div>
        <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:12px;font-size:0.86rem;color:var(--muted);">
          <span><strong>${{h.Team}}</strong>: Rank #${{h.Rank}} &middot; Power ${{fmtSigned(h.Power_Rating)}} &middot; SOS ${{fmtSigned(h.SOS)}} &middot; Elo ${{h.Elo}}</span>
          <span><strong>${{a.Team}}</strong>: Rank #${{a.Rank}} &middot; Power ${{fmtSigned(a.Power_Rating)}} &middot; SOS ${{fmtSigned(a.SOS)}} &middot; Elo ${{a.Elo}}</span>
        </div>`;
    }}

    document.querySelectorAll(".tab-btn").forEach(btn => {{
      btn.addEventListener("click", () => {{
        document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
        document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
        btn.classList.add("active");
        document.getElementById(`panel-${{btn.dataset.tab}}`).classList.add("active");
      }});
    }});

    ["cfb", "cbb"].forEach(s => {{
      const col = s === "cfb" ? "var(--cfb)" : "var(--cbb)";
      populateConfDropdown(s);
      renderBarChart(`chart-${{s}}`, DATA[s], col);
      renderTeamTable(s, col);
      document.getElementById(`search-${{s}}`).addEventListener("input", () => renderTeamTable(s, col));
      document.getElementById(`conf-${{s}}`).addEventListener("change", () => renderTeamTable(s, col));
      document.getElementById(`limit-${{s}}`).addEventListener("change", () => renderTeamTable(s, col));
    }});
    renderConfTable("table-cfb-conf", DATA.cfb_conf);
    renderConfTable("table-cbb-conf", DATA.cbb_conf);

    document.getElementById("sim-sport").addEventListener("change", populateSimTeams);
    document.getElementById("sim-home").addEventListener("change", updateSim);
    document.getElementById("sim-away").addEventListener("change", updateSim);
    document.getElementById("sim-venue").addEventListener("change", updateSim);
    populateSimTeams();
  </script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Build College Football & Basketball Rankings HTML Dashboard")
    parser.add_argument("--demo", action="store_true", help="Build demo index.html without calling live APIs")
    parser.add_argument("--out", type=str, default="index.html", help="Output HTML file path")
    args = parser.parse_args()

    now_et = datetime.now(ZoneInfo("America/New_York"))
    updated_label = now_et.strftime("%b %d, %Y at %I:%M %p ET")

    if args.demo:
        cfb_df, cfb_conf, cbb_df, cbb_conf = make_demo_data()
    else:
        api_key = os.environ.get("CBBD_API_KEY") or os.environ.get("CFBD_API_KEY")
        if not api_key:
            raise ValueError("Set the CBBD_API_KEY environment variable (or GitHub Actions secret).")
        cfb_df, cfb_conf = fetch_cfb_rankings(api_key)
        cbb_df, cbb_conf = fetch_cbb_rankings(api_key)

    Path("data").mkdir(exist_ok=True)
    cfb_df.to_csv("data/cfb_rankings.csv", index=False)
    cbb_df.to_csv("data/cbb_rankings.csv", index=False)

    html = render_html(cfb_df, cfb_conf, cbb_df, cbb_conf, updated_label)
    Path(args.out).write_text(html, encoding="utf-8")
    print(f"Wrote {args.out} ({len(cfb_df)} CFB teams, {len(cbb_df)} CBB teams) — {updated_label}")


if __name__ == "__main__":
    main()
