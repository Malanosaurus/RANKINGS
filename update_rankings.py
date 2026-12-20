"""
Automated College Football (FBS) & Men's College Basketball (D-I) Power & Resume Rankings
=========================================================================================
Drop-in upgrade for `update_rankings.py` in your GitHub Pages + 9:00 AM GitHub Actions repo.

Features:
  1. Recency-weighted SRS (60-day half-life) + daily rank-change arrows (↑ / ↓ / — / NEW).
  2. Advanced Offense / Defense efficiency ranks (CFBD EPA/play, CBBD Adjusted Efficiency).
  3. Separate Resume Rank (ESPN-style Strength of Record) + Power vs. Resume sort toggle.
  4. Championship Contender Tiers (`Title Favorite`, `True Contender`, `Dark Horse`, `Longshot`)
     powered by 2,000 Monte Carlo bracket simulations (12-Team CFP for football, 64-Team
     March Madness bracket for basketball) plus two-way Offense/Defense balance checks.

Usage:
    export CBBD_API_KEY="your-free-key"
    python update_rankings.py          # Live build -> index.html + data/*.csv
    python update_rankings.py --demo   # Offline test build without API key
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from scipy.stats import norm

CFBD_BASE = "https://api.collegefootballdata.com"
CBBD_BASE = "https://api.collegebasketballdata.com"

_NOW_ET = datetime.now(ZoneInfo("America/New_York"))
CFB_YEAR = _NOW_ET.year if _NOW_ET.month >= 8 else _NOW_ET.year - 1
CBB_CURRENT_SEASON = _NOW_ET.year + 1 if _NOW_ET.month >= 11 else _NOW_ET.year
CBB_PRIOR_SEASON = CBB_CURRENT_SEASON - 1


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


def find_nested_num(obj, target_keys: set[str]) -> float | None:
    if not isinstance(obj, dict):
        return None
    for k, v in obj.items():
        if k.lower() in target_keys and isinstance(v, (int, float)) and not np.isnan(v):
            return float(v)
    for v in obj.values():
        if isinstance(v, dict):
            found = find_nested_num(v, target_keys)
            if found is not None:
                return found
    return None


def compute_power_and_resume_rankings(
    games_df: pd.DataFrame,
    hca_pts: float,
    margin_cap: float,
    sigma_pts: float,
    bench_power: float,
    elo_hca: float = 65.0,
    ridge_lambda: float = 2.0,
    recency_half_life_days: float = 60.0,
    prior_srs: dict[str, float] | None = None,
    prior_weight: float = 0.0,
    min_games: int = 1,
    pace_target: float | None = None,
    ot_margin_cap: float | None = None,
) -> pd.DataFrame:
    """
    Compute:
      - Recency-weighted Regularized SRS (65%) + Margin-Adjusted Elo (35%) -> Power_Rating & Rank
      - Strength of Record / Resume Score (pure wins/losses vs. Top-25 benchmark) -> Resume_Rank
    """
    df = games_df.sort_values("game_date").reset_index(drop=True).copy()
    max_date = df["game_date"].max()
    teams = sorted(set(df["home_team"]).union(set(df["away_team"])))
    idx_map = {t: i for i, t in enumerate(teams)}
    n = len(teams)

    xtx = np.zeros((n, n), dtype=float)
    xty = np.zeros(n, dtype=float)

    wins = {t: 0 for t in teams}
    losses = {t: 0 for t in teams}
    margins = {t: [] for t in teams}
    pts_for = {t: [] for t in teams}
    pts_against = {t: [] for t in teams}
    game_log = {t: [] for t in teams}
    confs: dict[str, str] = {}
    elo = {t: 1500.0 + (12.0 * prior_srs.get(t, 0.0) if prior_srs else 0.0) for t in teams}

    for _, row in df.iterrows():
        h = row["home_team"]
        a = row["away_team"]
        i, j = idx_map[h], idx_map[a]
        neutral = int(row["neutral_site"])
        h_pts = float(row["home_score"])
        a_pts = float(row["away_score"])
        raw_margin = h_pts - a_pts

        if row.get("home_conf"):
            confs[h] = str(row["home_conf"])
        if row.get("away_conf"):
            confs[a] = str(row["away_conf"])

        if raw_margin > 0:
            wins[h] += 1
            losses[a] += 1
            h_win, a_win = 1.0, 0.0
        elif raw_margin < 0:
            wins[a] += 1
            losses[h] += 1
            h_win, a_win = 0.0, 1.0
        else:
            h_win, a_win = 0.5, 0.5

        margins[h].append(raw_margin)
        margins[a].append(-raw_margin)
        pts_for[h].append(h_pts)
        pts_against[h].append(a_pts)
        pts_for[a].append(a_pts)
        pts_against[a].append(h_pts)

        h_venue = 0.0 if neutral else hca_pts
        game_log[h].append((a, h_win, h_venue))
        game_log[a].append((h, a_win, -h_venue))

        days_ago = max(0.0, float((max_date - row["game_date"]).days))
        w = 0.5 ** (days_ago / recency_half_life_days) if recency_half_life_days > 0 else 1.0

        srs_raw_m = raw_margin
        is_ot = int(row.get("is_ot", 0) or 0)
        if ot_margin_cap is not None and is_ot:
            # Game was tied after regulation: dampen OT fluke runs in SRS
            srs_raw_m = float(np.sign(raw_margin) * ot_margin_cap) if raw_margin != 0 else 0.0
        elif pace_target is not None:
            g_pace = row.get("game_pace", np.nan)
            if pd.isna(g_pace) or not g_pace:
                # Fallback possession estimate from total points (~2.08 pts per 2-team possession)
                g_pace = float(np.clip((h_pts + a_pts) / 2.08, 54.0, 84.0))
            else:
                g_pace = float(np.clip(float(g_pace), 54.0, 84.0))
            srs_raw_m = raw_margin * (pace_target / g_pace)

        adj_m = srs_raw_m - h_venue
        capped_m = float(np.clip(adj_m, -margin_cap, margin_cap))

        xtx[i, i] += w
        xtx[j, j] += w
        xtx[i, j] -= w
        xtx[j, i] -= w
        xty[i] += w * capped_m
        xty[j] -= w * capped_m

        elo_gap = (elo[h] + (0.0 if neutral else elo_hca)) - elo[a]
        exp_h = 1.0 / (1.0 + 10.0 ** (-elo_gap / 400.0))
        mov = np.log(abs(raw_margin) + 1.0) * (2.2 / ((abs(elo_gap) * 0.001) + 2.2))
        delta = 20.0 * mov * (h_win - exp_h)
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
        opps = [o for o, _, _ in game_log[t]]
        sos = float(np.mean([srs_map[o] for o in opps])) if opps else 0.0
        avg_m = float(np.mean(margins[t])) if margins[t] else 0.0

        resume_score = 0.0
        for opp, won_val, v_adj in game_log[t]:
            exp_bench_win = float(norm.cdf((bench_power - srs_map[opp] + v_adj) / sigma_pts))
            resume_score += won_val - exp_bench_win

        rows.append(
            {
                "Team": t,
                "Conf": confs.get(t, "Independent") or "Independent",
                "Games": gp,
                "Record": f"{wins[t]}-{losses[t]}",
                "SRS": srs_map[t],
                "SOS": sos,
                "Elo": elo[t],
                "Resume_Score": resume_score,
                "Avg_Margin": avg_m,
                "PPG": float(np.mean(pts_for[t])),
                "PAPG": float(np.mean(pts_against[t])),
            }
        )

    out = pd.DataFrame(rows)
    elo_std = out["Elo"].std() or 1.0
    srs_std = out["SRS"].std() or 1.0
    elo_pts = ((out["Elo"] - out["Elo"].mean()) / elo_std) * srs_std
    out["Power_Rating"] = 0.65 * out["SRS"] + 0.35 * elo_pts
    out["Resume_Rank"] = out["Resume_Score"].rank(ascending=False, method="min").astype(int)

    out = out.sort_values("Power_Rating", ascending=False).reset_index(drop=True)
    out.insert(0, "Rank", np.arange(1, len(out) + 1))

    for col in ["Power_Rating", "SRS", "SOS", "Resume_Score", "Avg_Margin", "PPG", "PAPG"]:
        out[col] = out[col].round(2)
    out["Elo"] = out["Elo"].round(1)
    return out


def attach_rank_delta(new_df: pd.DataFrame, prev_csv_path: Path) -> pd.DataFrame:
    df = new_df.copy()
    if not prev_csv_path.exists():
        df["Rank_Delta"] = 0
        df["Rank_Delta_Label"] = "—"
        return df

    try:
        prev = pd.read_csv(prev_csv_path)
        prev_map = {str(r["Team"]): int(r["Rank"]) for _, r in prev.iterrows() if pd.notna(r.get("Rank"))}
        prev_delta_map = {
            str(r["Team"]): int(r["Rank_Delta"])
            for _, r in prev.iterrows()
            if "Rank_Delta" in prev.columns and pd.notna(r.get("Rank_Delta"))
        }
        prev_label_map = {
            str(r["Team"]): str(r["Rank_Delta_Label"])
            for _, r in prev.iterrows()
            if "Rank_Delta_Label" in prev.columns and pd.notna(r.get("Rank_Delta_Label"))
        }
    except Exception:
        df["Rank_Delta"] = 0
        df["Rank_Delta_Label"] = "—"
        return df

    deltas, labels = [], []
    for _, row in df.iterrows():
        t = str(row["Team"])
        cur_r = int(row["Rank"])
        if t not in prev_map:
            deltas.append(0)
            labels.append("NEW")
        else:
            d = prev_map[t] - cur_r
            deltas.append(d)
            if d > 0:
                labels.append(f"↑{d}")
            elif d < 0:
                labels.append(f"↓{abs(d)}")
            else:
                labels.append("—")

    # If no rankings changed since the last run (e.g., off-day or same-day re-run),
    # carry forward the most recent movement so Riser/Faller cards stay populated.
    if not any(d != 0 for d in deltas) and any(v != 0 for v in prev_delta_map.values()):
        deltas = [prev_delta_map.get(str(r["Team"]), 0) for _, r in df.iterrows()]
        labels = [prev_label_map.get(str(r["Team"]), "—") for _, r in df.iterrows()]

    df["Rank_Delta"] = deltas
    df["Rank_Delta_Label"] = labels
    return df


def serialize_completed_games(games_df: pd.DataFrame) -> list[dict]:
    """Serialize completed games compactly (stored once per game) for team resume views."""
    if games_df is None or games_df.empty:
        return []
    df = games_df.sort_values("game_date", ascending=False)
    out: list[dict] = []
    for _, r in df.iterrows():
        dt = r["game_date"]
        d_str = dt.strftime("%Y-%m-%d") if pd.notna(dt) else ""
        out.append(
            {
                "d": d_str,
                "h": str(r["home_team"]),
                "a": str(r["away_team"]),
                "hs": int(round(float(r["home_score"]))),
                "as": int(round(float(r["away_score"]))),
                "n": int(bool(r.get("neutral_site", 0))),
            }
        )
    return out


def attach_cfb_advanced_efficiency(df: pd.DataFrame, api_key: str) -> pd.DataFrame:
    out = df.copy()
    off_map: dict[str, float] = {}
    def_map: dict[str, float] = {}
    try:
        adv = api_get(CFBD_BASE, "/stats/season/advanced", api_key, {"year": CFB_YEAR})
        for rec in adv:
            team = get_any(rec, ["team", "school"])
            if not team:
                continue
            off_ppa = find_nested_num(rec.get("offense"), {"ppa"})
            def_ppa = find_nested_num(rec.get("defense"), {"ppa"})
            if off_ppa is not None:
                off_map[str(team).lower()] = off_ppa
            if def_ppa is not None:
                def_map[str(team).lower()] = def_ppa
    except Exception as exc:
        print(f"[warn] CFBD advanced EPA unavailable ({exc}); falling back to PPG/PAPG.")

    if len(off_map) >= 20:
        out["Off_Eff"] = out["Team"].str.lower().map(off_map)
        out["Def_Eff"] = out["Team"].str.lower().map(def_map)
        out["Eff_Unit"] = "EPA/play"
        out["Off_Eff"] = out["Off_Eff"].fillna(out["Off_Eff"].median()).round(3)
        out["Def_Eff"] = out["Def_Eff"].fillna(out["Def_Eff"].median()).round(3)
    else:
        out["Off_Eff"] = out["PPG"].round(1)
        out["Def_Eff"] = out["PAPG"].round(1)
        out["Eff_Unit"] = "PPG"

    out["Off_Rank"] = out["Off_Eff"].rank(ascending=False, method="min").astype(int)
    out["Def_Rank"] = out["Def_Eff"].rank(ascending=True, method="min").astype(int)
    return out


def attach_cbb_advanced_efficiency(df: pd.DataFrame, api_key: str) -> pd.DataFrame:
    out = df.copy()
    off_map: dict[str, float] = {}
    def_map: dict[str, float] = {}
    try:
        adj = api_get(CBBD_BASE, "/ratings/adjusted", api_key, {"season": CBB_CURRENT_SEASON})
        for rec in adj:
            team = get_any(rec, ["team", "school", "teamName"])
            if not team:
                continue
            off_val = find_nested_num(rec, {"offensiverating", "adjoff", "adjo", "offense"})
            def_val = find_nested_num(rec, {"defensiverating", "adjdef", "adjd", "defense"})
            if off_val is not None:
                off_map[str(team).lower()] = off_val
            if def_val is not None:
                def_map[str(team).lower()] = def_val
    except Exception as exc:
        print(f"[warn] CBBD /ratings/adjusted unavailable ({exc}); falling back to PPG/PAPG.")

    if len(off_map) >= 50:
        out["Off_Eff"] = out["Team"].str.lower().map(off_map)
        out["Def_Eff"] = out["Team"].str.lower().map(def_map)
        out["Eff_Unit"] = "AdjEff"
        out["Off_Eff"] = out["Off_Eff"].fillna(out["Off_Eff"].median()).round(1)
        out["Def_Eff"] = out["Def_Eff"].fillna(out["Def_Eff"].median()).round(1)
    else:
        out["Off_Eff"] = out["PPG"].round(1)
        out["Def_Eff"] = out["PAPG"].round(1)
        out["Eff_Unit"] = "PPG"

    out["Off_Rank"] = out["Off_Eff"].rank(ascending=False, method="min").astype(int)
    out["Def_Rank"] = out["Def_Eff"].rank(ascending=True, method="min").astype(int)
    return out



def apply_predictive_power_blend(df: pd.DataFrame, sport: str = "cbb") -> pd.DataFrame:
    """
    Recompute Power_Rating as a predictive 3-part blend on each sport's true points-above-average scale:
      - CFB (raw EPA/play): 65% Recency-SRS (120d half-life) + 20% Net EPA + 15% Elo (on SRS scale)
      - CBB (AdjEff): 65% Net AdjEff + 30% Recency-SRS + 5% Elo on true points-per-68-possessions scale
      - Fallback (PPG only): 85% Recency-SRS + 15% Elo
    """
    out = df.copy()
    srs_std = float(out["SRS"].std()) or 1.0
    elo_std = float(out["Elo"].std()) or 1.0

    eff_unit = str(out["Eff_Unit"].iloc[0]) if ("Eff_Unit" in out.columns and not out.empty) else "PPG"
    if eff_unit == "AdjEff" and sport == "cbb" and "Off_Eff" in out.columns and "Def_Eff" in out.columns:
        # True points-per-68-possessions scale so November SRS shrinkage never compresses CBB spreads
        net_eff_68 = (out["Off_Eff"] - out["Def_Eff"]) * 0.68
        net_eff_68 = net_eff_68 - net_eff_68.mean()
        target_std = float(net_eff_68.std()) or 10.5
        srs_scaled = ((out["SRS"] - out["SRS"].mean()) / srs_std) * target_std
        elo_scaled = ((out["Elo"] - out["Elo"].mean()) / elo_std) * target_std
        out["Power_Rating"] = 0.65 * net_eff_68 + 0.30 * srs_scaled + 0.05 * elo_scaled
    elif eff_unit == "EPA/play" and "Off_Eff" in out.columns and "Def_Eff" in out.columns:
        net_eff = out["Off_Eff"] - out["Def_Eff"]
        eff_std = float(net_eff.std()) or 1.0
        eff_pts = ((net_eff - net_eff.mean()) / eff_std) * srs_std
        elo_pts = ((out["Elo"] - out["Elo"].mean()) / elo_std) * srs_std
        out["Power_Rating"] = 0.65 * out["SRS"] + 0.20 * eff_pts + 0.15 * elo_pts
    else:
        elo_pts = ((out["Elo"] - out["Elo"].mean()) / elo_std) * srs_std
        out["Power_Rating"] = 0.85 * out["SRS"] + 0.15 * elo_pts

    out["Power_Rating"] = out["Power_Rating"].round(2)
    out = out.sort_values("Power_Rating", ascending=False).reset_index(drop=True)
    out["Rank"] = np.arange(1, len(out) + 1)
    return out


def _is_valid_team_name(name: object) -> bool:
    if name is None:
        return False
    s = str(name).strip()
    return bool(s) and s.upper() not in {"TBD", "TBA", "NONE", "NULL"}


def extract_postseason_status(raw_games: list[dict], sport: str) -> dict | None:
    """
    Detect live CFP (CFB) or NCAA Tournament (CBB) status from raw API game records.
    Returns None during the regular season / conference tournaments so projected
    bracket simulations run normally. Once the actual playoff/tournament field or
    results appear, returns:
      {
        "active": True,
        "field": set[str],
        "eliminated": set[str],
        "alive": set[str],
        "champion": str | None,
        "scheduled_games": list[dict],
      }
    """
    if not raw_games:
        return None

    field: set[str] = set()
    eliminated: set[str] = set()
    completed_count = 0
    champion: str | None = None
    scheduled_games: list[dict] = []

    for g in raw_games:
        season_type = str(get_any(g, ["seasonType", "season_type"], "")).strip().lower()
        notes = str(get_any(g, ["notes", "gameNotes"], "")).strip().lower()
        tournament = str(get_any(g, ["tournament"], "")).strip().lower()
        playoff_obj = g.get("playoff") if isinstance(g.get("playoff"), dict) else {}

        is_target_tourney = False
        is_title_game = False

        if sport == "cfb":
            if season_type != "postseason" and not playoff_obj:
                continue
            comp = str(playoff_obj.get("competition", "")).strip().lower()
            rnd = str(playoff_obj.get("round", "")).strip().lower()
            rnd_name = str(playoff_obj.get("roundName", "")).strip().lower()
            if comp == "cfp":
                is_target_tourney = True
            elif (
                "college football playoff" in notes
                or "cfp " in notes
                or notes.startswith("cfp")
                or ("national championship" in notes and "fcs" not in notes)
            ):
                is_target_tourney = True
            if is_target_tourney and (
                rnd == "championship"
                or "national championship" in rnd_name
                or ("national championship" in notes and "fcs" not in notes)
            ):
                is_title_game = True
        else:
            # Exclude NIT, CBI, CIT, Crown, and Conference Tournaments
            non_ncaa = any(
                tok in tournament or tok in notes
                for tok in ("national invitation", "cbi", "cit", "crown", "vegas 16", "conference")
            ) or tournament == "nit" or notes.startswith("nit ") or " nit " in notes or "nit -" in notes
            if non_ncaa:
                continue
            if tournament == "ncaa" or "ncaa tournament" in tournament or "ncaa men" in tournament or "march madness" in tournament:
                is_target_tourney = True
            elif season_type == "postseason" and any(
                kw in notes for kw in ("ncaa", "march madness", "final four", "sweet 16", "elite 8", "national championship")
            ):
                is_target_tourney = True
            if is_target_tourney and ("national championship" in notes or "championship game" in notes):
                is_title_game = True

        if not is_target_tourney:
            continue

        home = get_any(g, ["homeTeam", "home_team", "home"])
        away = get_any(g, ["awayTeam", "away_team", "away"])
        h_valid = _is_valid_team_name(home)
        a_valid = _is_valid_team_name(away)
        h_name = str(home).strip() if h_valid else None
        a_name = str(away).strip() if a_valid else None

        if h_name:
            field.add(h_name)
        if a_name:
            field.add(a_name)

        h_pts = get_any(g, ["homePoints", "home_points", "homeScore"])
        a_pts = get_any(g, ["awayPoints", "away_points", "awayScore"])
        completed = bool(get_any(g, ["completed"], False)) or str(get_any(g, ["status"], "")).lower() in {"final", "completed"}
        if h_pts is not None and a_pts is not None and h_name and a_name and (completed or float(h_pts) != float(a_pts)):
            if float(h_pts) != float(a_pts):
                completed_count += 1
                winner = h_name if float(h_pts) > float(a_pts) else a_name
                loser = a_name if float(h_pts) > float(a_pts) else h_name
                eliminated.add(loser)
                if is_title_game:
                    champion = winner
        elif h_name and a_name:
            scheduled_games.append(
                {
                    "home": h_name,
                    "away": a_name,
                    "neutral": bool(get_any(g, ["neutralSite", "neutral_site"], True)),
                }
            )

    min_field = 4 if sport == "cfb" else 16
    if completed_count == 0 and len(field) < min_field:
        return None

    alive = field - eliminated
    if champion is None and len(alive) == 1 and completed_count >= (10 if sport == "cfb" else 60):
        champion = next(iter(alive))
    if champion is not None:
        eliminated = field - {champion}
        alive = {champion}

    return {
        "active": True,
        "field": field,
        "eliminated": eliminated,
        "alive": alive,
        "champion": champion,
        "scheduled_games": scheduled_games,
    }


def _sim_generic_bracket(
    teams: np.ndarray,
    rtgs: np.ndarray,
    sigma: float,
    n_sims: int,
    rng: np.random.Generator,
    scheduled_games: list[dict] | None = None,
    sport: str = "cfb",
) -> dict[str, float]:
    """
    Simulate remaining single-elimination tournament for any number of surviving teams (>= 2).
    Uses actual scheduled upcoming playoff matchups first (preserving CFB R1 home advantage),
    then runs a neutral-site seeded knockout bracket for the remaining advancing teams.
    """
    n = len(teams)
    if n == 0:
        return {}
    if n == 1:
        return {str(teams[0]): 100.0}

    team_to_idx = {str(t): i for i, t in enumerate(teams)}
    rtg_map = {i: float(rtgs[i]) for i in range(n)}

    # Identify valid scheduled matchups between two currently alive teams
    active_matchups: list[tuple[int, int, float]] = []
    paired_indices: set[int] = set()
    for g in (scheduled_games or []):
        h, a = g.get("home"), g.get("away")
        if h in team_to_idx and a in team_to_idx:
            hi, ai = team_to_idx[h], team_to_idx[a]
            if hi != ai and hi not in paired_indices and ai not in paired_indices:
                hca = 2.5 if (sport == "cfb" and not g.get("neutral", True)) else 0.0
                active_matchups.append((hi, ai, hca))
                paired_indices.add(hi)
                paired_indices.add(ai)

    # First, simulate any currently scheduled matchups; unpaired alive teams (byes / already advanced) move on
    advancing_cols: list[np.ndarray] = []
    for i in range(n):
        if i not in paired_indices:
            advancing_cols.append(np.full(n_sims, i, dtype=int))
    for hi, ai, hca in active_matchups:
        p_h = norm.cdf((rtg_map[hi] - rtg_map[ai] + hca) / sigma)
        h_wins = rng.random(n_sims) < p_h
        advancing_cols.append(np.where(h_wins, hi, ai))

    if not advancing_cols:
        return {}

    pool = np.column_stack(advancing_cols)  # shape: (n_sims, k)
    k = pool.shape[1]

    # If k > 1, play remaining neutral-site knockout rounds (with top-rated byes if k is not a power of 2)
    while k > 1:
        # Sort each simulation row by Power_Rating descending so top remaining teams get byes / proper seeding
        pool_rtgs = rtgs[pool]
        sort_ord = np.argsort(-pool_rtgs, axis=1)
        pool = np.take_along_axis(pool, sort_ord, axis=1)

        pow2 = 1
        while pow2 * 2 <= k:
            pow2 *= 2
        if k == pow2:
            # Standard bracket pairing (1 vs k, 2 vs k-1, ...)
            half = k // 2
            a_idx = pool[:, :half]
            b_idx = pool[:, k - 1 : half - 1 : -1]
            p_a = norm.cdf((rtgs[a_idx] - rtgs[b_idx]) / sigma)
            a_wins = rng.random(p_a.shape) < p_a
            pool = np.where(a_wins, a_idx, b_idx)
        else:
            # Play-in / partial round: bottom 2*(k - pow2) teams play, top (2*pow2 - k) get byes
            n_byes = 2 * pow2 - k
            byes = pool[:, :n_byes]
            play_teams = pool[:, n_byes:]
            m = play_teams.shape[1]
            a_idx = play_teams[:, : m // 2]
            b_idx = play_teams[:, m - 1 : m // 2 - 1 : -1]
            p_a = norm.cdf((rtgs[a_idx] - rtgs[b_idx]) / sigma)
            a_wins = rng.random(p_a.shape) < p_a
            winners = np.where(a_wins, a_idx, b_idx)
            pool = np.concatenate([byes, winners], axis=1)
        k = pool.shape[1]

    champs = pool[:, 0]
    counts = np.bincount(champs, minlength=n)
    return {str(teams[i]): round((counts[i] / n_sims) * 100.0, 1) for i in range(n)}


def attach_championship_contenders(
    df: pd.DataFrame,
    sport: str,
    n_sims: int = 2000,
    seed: int = 42,
    postseason_status: dict | None = None,
) -> pd.DataFrame:
    """
    Estimate each team's National Championship probability via Monte Carlo bracket
    simulation and assign a Championship Contender Tier combining title odds with
    historical two-way (Offense + Defense) balance thresholds.
      - Regular season: projects 12-team CFP (CFB) or 64-team March Madness (CBB).
      - Active postseason: zeros out eliminated & non-qualifying teams and re-simulates
        remaining title odds solely among teams still alive (or locks 100% on Champion).
    """
    out = df.copy()
    rng = np.random.default_rng(seed)

    # Seed playoff/tournament field by 50% Power Rank + 50% Resume Rank (committee-style)
    out["_seed_score"] = 0.5 * out["Rank"] + 0.5 * out["Resume_Rank"]
    seeded = out.sort_values(["_seed_score", "Rank"]).reset_index(drop=True)

    title_probs: dict[str, float] = {t: 0.0 for t in out["Team"]}
    postseason_active = bool(postseason_status and postseason_status.get("active"))
    champion_team = postseason_status.get("champion") if postseason_active else None
    alive_teams: set[str] = set(postseason_status.get("alive", set())) if postseason_active else set()

    def sim_game_vec(r_a: np.ndarray, r_b: np.ndarray, sigma: float, hca: float = 0.0) -> np.ndarray:
        p_a = norm.cdf((r_a - r_b + hca) / sigma)
        return rng.random(len(r_a)) < p_a

    if postseason_active:
        if champion_team and champion_team in title_probs:
            title_probs[champion_team] = 100.0
        else:
            alive_df = seeded[seeded["Team"].isin(alive_teams)].copy().reset_index(drop=True)
            if len(alive_df) == 1:
                title_probs[str(alive_df.iloc[0]["Team"])] = 100.0
            elif len(alive_df) >= 2:
                sigma = 13.5 if sport == "cfb" else 11.2
                live_probs = _sim_generic_bracket(
                    alive_df["Team"].to_numpy(),
                    alive_df["Power_Rating"].to_numpy(),
                    sigma=sigma,
                    n_sims=n_sims,
                    rng=rng,
                    scheduled_games=postseason_status.get("scheduled_games"),
                    sport=sport,
                )
                for t, p in live_probs.items():
                    title_probs[t] = p
    elif sport == "cfb":
        field = seeded.head(12)
        if len(field) >= 12:
            teams = field["Team"].to_numpy()
            rtgs = field["Power_Rating"].to_numpy()
            sigma = 13.5

            # Vectorized 12-team CFP bracket across n_sims simulations
            # First round (higher seed hosts, +2.5 HCA): (8v9), (5v12), (6v11), (7v10)
            def play_idx(idx_a: np.ndarray, idx_b: np.ndarray, hca: float = 0.0) -> np.ndarray:
                a_wins = sim_game_vec(rtgs[idx_a], rtgs[idx_b], sigma, hca=hca)
                return np.where(a_wins, idx_a, idx_b)

            s = [np.full(n_sims, i, dtype=int) for i in range(12)]
            w_89 = play_idx(s[7], s[8], hca=2.5)
            w_512 = play_idx(s[4], s[11], hca=2.5)
            w_611 = play_idx(s[5], s[10], hca=2.5)
            w_710 = play_idx(s[6], s[9], hca=2.5)

            # Quarterfinals (neutral site): 1 vs 8/9, 4 vs 5/12, 3 vs 6/11, 2 vs 7/10
            qf1 = play_idx(s[0], w_89)
            qf2 = play_idx(s[3], w_512)
            qf3 = play_idx(s[2], w_611)
            qf4 = play_idx(s[1], w_710)

            # Semifinals & Championship (neutral site)
            sf1 = play_idx(qf1, qf2)
            sf2 = play_idx(qf3, qf4)
            champs = play_idx(sf1, sf2)

            counts = np.bincount(champs, minlength=12)
            for i in range(12):
                title_probs[str(teams[i])] = round((counts[i] / n_sims) * 100.0, 1)
    else:
        field_size = 64 if len(seeded) >= 64 else (32 if len(seeded) >= 32 else 16)
        field = seeded.head(field_size)
        if len(field) == field_size:
            teams = field["Team"].to_numpy()
            rtgs = field["Power_Rating"].to_numpy()
            sigma = 11.2

            # Standard bracket pairing order (1 vs 64, 32 vs 33, ...) so top seeds meet late
            order = [0]
            while len(order) < field_size:
                nxt = []
                m = len(order) * 2
                for x in order:
                    nxt.append(x)
                    nxt.append(m - 1 - x)
                order = nxt

            current = np.tile(np.array(order, dtype=int), (n_sims, 1))
            while current.shape[1] > 1:
                a_idx = current[:, 0::2]
                b_idx = current[:, 1::2]
                p_a = norm.cdf((rtgs[a_idx] - rtgs[b_idx]) / sigma)
                a_wins = rng.random(p_a.shape) < p_a
                current = np.where(a_wins, a_idx, b_idx)

            champs = current[:, 0]
            counts = np.bincount(champs, minlength=field_size)
            for i in range(field_size):
                title_probs[str(teams[i])] = round((counts[i] / n_sims) * 100.0, 1)

    out["Title_Prob"] = out["Team"].map(title_probs).fillna(0.0).round(1)

    # Historical two-way champion profile + Title_Prob thresholds (with live elimination status)
    tiers = []
    for _, r in out.iterrows():
        team_name = str(r["Team"])
        tp = float(r["Title_Prob"])
        off_r = int(r["Off_Rank"])
        def_r = int(r["Def_Rank"])

        if postseason_active:
            if champion_team and team_name == champion_team:
                tiers.append("Champion")
                continue
            if team_name not in alive_teams:
                tiers.append("Eliminated")
                continue

        if sport == "cfb":
            balanced = (off_r <= 25) and (def_r <= 30)
            if tp >= 8.0 and balanced:
                tiers.append("Title Favorite")
            elif tp >= 3.0 or (tp >= 1.5 and balanced):
                tiers.append("True Contender")
            elif tp >= 0.4 or (not postseason_active and int(r["Rank"]) <= 16):
                tiers.append("Dark Horse")
            else:
                tiers.append("Longshot")
        else:
            balanced = (off_r <= 30) and (def_r <= 40)
            if tp >= 5.0 and balanced:
                tiers.append("Title Favorite")
            elif tp >= 2.0 or (tp >= 1.0 and balanced):
                tiers.append("True Contender")
            elif tp >= 0.3 or (not postseason_active and int(r["Rank"]) <= 25):
                tiers.append("Dark Horse")
            else:
                tiers.append("Longshot")

    out["Contender_Tier"] = tiers
    return out.drop(columns=["_seed_score"])



def attach_ap_poll(df: pd.DataFrame, ap_map: dict[str, int]) -> pd.DataFrame:
    """Attach latest AP Top 25 rank and model disagreement (vs_AP = AP_Rank - Power_Rank)."""
    out = df.copy()
    ap_ranks, vs_ap_vals, vs_ap_labels = [], [], []
    for _, r in out.iterrows():
        t_key = str(r["Team"]).lower()
        pwr = int(r["Rank"])
        ap_r = ap_map.get(t_key)
        if ap_r is not None:
            diff = int(ap_r) - pwr
            ap_ranks.append(int(ap_r))
            vs_ap_vals.append(diff)
            vs_ap_labels.append(f"+{diff}" if diff > 0 else (str(diff) if diff < 0 else "0"))
        else:
            ap_ranks.append(None)
            if pwr <= 25:
                diff = 26 - pwr
                vs_ap_vals.append(diff)
                vs_ap_labels.append(f"+{diff}+")
            else:
                vs_ap_vals.append(0)
                vs_ap_labels.append("—")
    out["AP_Rank"] = ap_ranks
    out["vs_AP"] = vs_ap_vals
    out["vs_AP_Label"] = vs_ap_labels
    return out


def fetch_cfb_ap_poll(api_key: str) -> dict[str, int]:
    """Fetch the latest week's AP Top 25 from CFBD /rankings."""
    ap_map: dict[str, int] = {}
    try:
        data = api_get(CFBD_BASE, "/rankings", api_key, {"year": CFB_YEAR})
        if not isinstance(data, list) or not data:
            return ap_map
        # Sort by week descending and grab the most recent AP Top 25 poll
        sorted_weeks = sorted(data, key=lambda x: (str(x.get("seasonType", "")), int(x.get("week") or 0)), reverse=True)
        for wk in sorted_weeks:
            for poll in (wk.get("polls") or []):
                pname = str(poll.get("poll") or "").lower()
                if "ap" in pname:
                    for entry in (poll.get("ranks") or []):
                        school = get_any(entry, ["school", "team"])
                        rk = get_any(entry, ["rank"])
                        if school and rk is not None:
                            ap_map[str(school).lower()] = int(rk)
                    if ap_map:
                        return ap_map
    except Exception as exc:
        print(f"[warn] CFBD AP Poll unavailable ({exc}).")
    return ap_map


def fetch_cbb_ap_poll(api_key: str) -> dict[str, int]:
    """Fetch the latest AP Top 25 from CBBD /rankings."""
    ap_map: dict[str, int] = {}
    try:
        data = api_get(CBBD_BASE, "/rankings", api_key, {"season": CBB_CURRENT_SEASON})
        if not isinstance(data, list) or not data:
            return ap_map
        # Filter to AP poll entries and keep the latest week/pollDate
        ap_rows = [r for r in data if "ap" in str(get_any(r, ["pollType", "poll"], "")).lower()]
        if not ap_rows:
            return ap_map
        latest_key = max(
            (int(get_any(r, ["week"], 0) or 0), str(get_any(r, ["pollDate", "date"], "")))
            for r in ap_rows
        )
        for r in ap_rows:
            cur_key = (int(get_any(r, ["week"], 0) or 0), str(get_any(r, ["pollDate", "date"], "")))
            if cur_key == latest_key:
                team = get_any(r, ["team", "school"])
                rk = get_any(r, ["ranking", "rank"])
                if team and rk is not None:
                    ap_map[str(team).lower()] = int(rk)
    except Exception as exc:
        print(f"[warn] CBBD AP Poll unavailable ({exc}).")
    return ap_map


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
                "Title_Odds_Sum": round(float(grp["Title_Prob"].sum()), 1),
                "Top_Team": f"{top['Team']} (#{int(top['Rank'])})",
            }
        )
    out = pd.DataFrame(rows).sort_values("Avg_Power", ascending=False).reset_index(drop=True)
    out.insert(0, "Conf_Rank", np.arange(1, len(out) + 1))
    return out



def build_top_upcoming_games(
    raw_games: list,
    rankings_df: pd.DataFrame,
    sport: str,
    window_days: int,
    limit: int = 15,
) -> list[dict]:
    """
    Score upcoming unplayed games within `window_days` (US/Eastern) by a 0-100
    Watch_Score combining team quality (both teams' Power Ratings) and closeness
    of the projected margin, plus flag Upset Watch matchups.
    """
    if rankings_df.empty or not raw_games:
        return []

    now_et = datetime.now(ZoneInfo("America/New_York"))
    start_dt = pd.Timestamp(now_et.date())
    end_dt = start_dt + pd.Timedelta(days=window_days)

    rank_lookup = {str(r["Team"]).lower(): r for _, r in rankings_df.iterrows()}
    hca = 2.5 if sport == "cfb" else 3.0
    sigma = 13.5 if sport == "cfb" else 11.2
    p_max = max(float(rankings_df["Power_Rating"].max()), 10.0)
    p_min = float(rankings_df["Power_Rating"].quantile(0.25))

    upcoming = []
    for g in raw_games:
        h_pts = get_any(g, ["homePoints", "home_points", "homeScore"])
        a_pts = get_any(g, ["awayPoints", "away_points", "awayScore"])
        if h_pts is not None and a_pts is not None:
            continue  # already completed

        dt_raw = get_any(g, ["startDate", "start_date", "date"])
        if not dt_raw:
            continue
        try:
            g_ts = pd.to_datetime(dt_raw, utc=True).tz_convert("America/New_York")
        except Exception:
            continue
        g_day = pd.Timestamp(g_ts.date())
        if not (start_dt <= g_day <= end_dt):
            continue

        h_name = str(get_any(g, ["homeTeam", "home_team", "home"], ""))
        a_name = str(get_any(g, ["awayTeam", "away_team", "away"], ""))
        hr = rank_lookup.get(h_name.lower())
        ar = rank_lookup.get(a_name.lower())
        if hr is None or ar is None:
            continue

        neutral = bool(get_any(g, ["neutralSite", "neutral_site"], False))
        proj_margin = (float(hr["Power_Rating"]) - float(ar["Power_Rating"])) + (0.0 if neutral else hca)
        h_win_prob = float(norm.cdf(proj_margin / sigma))
        a_win_prob = 1.0 - h_win_prob

        # Quality (0-1) favors matchups where BOTH teams are strong (min + avg)
        avg_p = 0.5 * (float(hr["Power_Rating"]) + float(ar["Power_Rating"]))
        min_p = min(float(hr["Power_Rating"]), float(ar["Power_Rating"]))
        qual_raw = 0.65 * avg_p + 0.35 * min_p
        qual_norm = float(np.clip((qual_raw - p_min) / max(p_max - p_min, 1.0), 0.0, 1.0))

        # Closeness (0-1) rewards tight projected spreads
        close_norm = float(np.exp(-abs(proj_margin) / 11.0))
        watch_score = round((0.68 * qual_norm + 0.32 * close_norm) * 100.0, 1)

        # Tag Marquee vs. Upset Watch
        h_rk, a_rk = int(hr["Rank"]), int(ar["Rank"])
        tag = ""
        if h_rk <= 25 and a_rk <= 25:
            tag = "Top-25 Clash"
        elif (a_rk - h_rk >= 10 and a_win_prob >= 0.32) or (h_rk - a_rk >= 10 and h_win_prob >= 0.32):
            tag = "Upset Watch"
        elif min(h_rk, a_rk) <= 15 and abs(proj_margin) <= 6.5:
            tag = "Close Test"

        fav_team = hr["Team"] if proj_margin >= 0 else ar["Team"]
        upcoming.append(
            {
                "date_label": g_ts.strftime("%a %b %d · %I:%M %p ET").replace(" 0", " "),
                "sort_ts": g_ts.isoformat(),
                "away_team": str(ar["Team"]),
                "away_rank": a_rk,
                "away_rec": str(ar["Record"]),
                "home_team": str(hr["Team"]),
                "home_rank": h_rk,
                "home_rec": str(hr["Record"]),
                "neutral": neutral,
                "fav_team": str(fav_team),
                "proj_margin": round(abs(proj_margin), 1),
                "home_prob": round(h_win_prob * 100.0, 1),
                "away_prob": round(a_win_prob * 100.0, 1),
                "watch_score": watch_score,
                "tag": tag,
            }
        )

    upcoming.sort(key=lambda x: (-x["watch_score"], x["sort_ts"]))
    return upcoming[:limit]


def _parse_cfb_games(raw: list) -> tuple[pd.DataFrame, set[str]]:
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
    return pd.DataFrame(rows), fbs_teams


def fetch_cfb_rankings(api_key: str) -> tuple[pd.DataFrame, pd.DataFrame, list[dict], list[dict]]:
    global CFB_YEAR
    raw = api_get(CFBD_BASE, "/games", api_key, {"year": CFB_YEAR, "classification": "fbs", "seasonType": "both"})
    cur_df, fbs_teams = _parse_cfb_games(raw)
    if len(cur_df) < 15:
        print(f"[info] Only {len(cur_df)} completed {CFB_YEAR} CFB games so far; falling back to {CFB_YEAR - 1}.")
        CFB_YEAR -= 1
        raw = api_get(CFBD_BASE, "/games", api_key, {"year": CFB_YEAR, "classification": "fbs", "seasonType": "both"})
        cur_df, fbs_teams = _parse_cfb_games(raw)

    # Light decaying preseason prior from prior year's FBS SRS (anchors Weeks 1-4, fades by November)
    prior_srs: dict[str, float] | None = None
    prior_weight = 0.0
    try:
        prior_raw = api_get(CFBD_BASE, "/games", api_key, {"year": CFB_YEAR - 1, "classification": "fbs", "seasonType": "both"})
        prior_df, _ = _parse_cfb_games(prior_raw)
        if len(prior_df) >= 100:
            prior_ranks = compute_power_and_resume_rankings(
                prior_df, hca_pts=2.5, margin_cap=28.0, sigma_pts=13.5, bench_power=12.0, ridge_lambda=1.5, min_games=5
            )
            prior_srs = {r["Team"]: 0.50 * r["SRS"] for _, r in prior_ranks.iterrows()}
            prior_weight = 2.5
    except Exception as exc:
        print(f"[warn] CFB prior-season anchor unavailable ({exc}); running without prior.")

    # Dynamic min_games so the table populates cleanly starting Week 1 next season
    gp_counts = pd.concat([cur_df["home_team"], cur_df["away_team"]]).value_counts()
    med_gp = int(gp_counts.median()) if not gp_counts.empty else 1
    dyn_min_games = min(5, max(1, med_gp // 2))

    all_ranks = compute_power_and_resume_rankings(
        cur_df,
        hca_pts=2.5,
        margin_cap=28.0,
        sigma_pts=13.5,
        bench_power=12.0,
        ridge_lambda=1.5,
        recency_half_life_days=120.0,
        prior_srs=prior_srs,
        prior_weight=prior_weight,
        min_games=dyn_min_games,
    )
    fbs_ranks = all_ranks[all_ranks["Team"].isin(fbs_teams)].copy().reset_index(drop=True)
    fbs_ranks["Rank"] = np.arange(1, len(fbs_ranks) + 1)
    fbs_ranks["Resume_Rank"] = fbs_ranks["Resume_Score"].rank(ascending=False, method="min").astype(int)
    fbs_ranks = attach_cfb_advanced_efficiency(fbs_ranks, api_key)
    fbs_ranks = apply_predictive_power_blend(fbs_ranks, sport="cfb")
    cfb_postseason = extract_postseason_status(raw, sport="cfb")
    if cfb_postseason:
        print(f"[info] CFB CFP live tracking active: {len(cfb_postseason['alive'])} alive, {len(cfb_postseason['eliminated'])} eliminated.")
    fbs_ranks = attach_championship_contenders(fbs_ranks, sport="cfb", postseason_status=cfb_postseason)
    fbs_ranks = attach_ap_poll(fbs_ranks, fetch_cfb_ap_poll(api_key))
    fbs_ranks = attach_rank_delta(fbs_ranks, Path("data/cfb_rankings.csv"))
    top_games = build_top_upcoming_games(raw, fbs_ranks, sport="cfb", window_days=7, limit=15)
    return fbs_ranks, rank_conferences(fbs_ranks, min_teams=3), top_games, serialize_completed_games(cur_df)


def fetch_cbb_rankings(api_key: str) -> tuple[pd.DataFrame, pd.DataFrame, list[dict], list[dict]]:
    global CBB_CURRENT_SEASON, CBB_PRIOR_SEASON
    def load_season(season: int) -> pd.DataFrame:
        raw = api_get(CBBD_BASE, "/games", api_key, {"season": season})
        pace_map: dict[int, float] = {}
        try:
            box_raw = api_get(CBBD_BASE, "/games/teams", api_key, {"season": season})
            for rec in box_raw:
                gid = get_any(rec, ["gameId", "id"])
                pc = find_nested_num(rec, {"pace", "possessions"})
                if gid is not None and pc is not None:
                    pace_map[int(gid)] = pc
        except Exception:
            pass

        rows = []
        for g in raw:
            h_pts = get_any(g, ["homePoints", "homeScore"])
            a_pts = get_any(g, ["awayPoints", "awayScore"])
            if h_pts is None or a_pts is None:
                continue
            gid = get_any(g, ["id", "gameId"])
            h_periods = get_any(g, ["homePeriodPoints", "homeLineScores"], [])
            status_str = str(get_any(g, ["status"], "")).upper()
            periods_val = get_any(g, ["periods", "period"], 2)
            is_ot = int(
                (isinstance(h_periods, list) and len(h_periods) > 2)
                or (isinstance(periods_val, (int, float)) and periods_val > 2)
                or ("OT" in status_str)
            )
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
                    "is_ot": is_ot,
                    "game_pace": pace_map.get(int(gid), np.nan) if gid is not None else np.nan,
                }
            )
        return pd.DataFrame(rows)

    prior_df = load_season(CBB_PRIOR_SEASON)
    cur_raw_cbb = api_get(CBBD_BASE, "/games", api_key, {"season": CBB_CURRENT_SEASON})
    cur_df = load_season(CBB_CURRENT_SEASON)

    prior_ranks = compute_power_and_resume_rankings(
        prior_df,
        hca_pts=3.0,
        margin_cap=22.0,
        sigma_pts=11.2,
        bench_power=11.0,
        ridge_lambda=2.0,
        min_games=10,
        pace_target=68.0,
        ot_margin_cap=1.5,
    )
    prior_srs = {r["Team"]: 0.50 * r["SRS"] for _, r in prior_ranks.iterrows()}
    d1_teams = set(prior_ranks["Team"])

    # Exclude non-D1 opponents (Division II / NAIA) before solving SRS & Elo
    cur_d1_df = cur_df[cur_df["home_team"].isin(d1_teams) & cur_df["away_team"].isin(d1_teams)].copy()
    if len(cur_d1_df) < 15:
        print(f"[info] Only {len(cur_d1_df)} completed {CBB_CURRENT_SEASON} D-I CBB games; falling back to {CBB_PRIOR_SEASON}.")
        CBB_CURRENT_SEASON -= 1
        CBB_PRIOR_SEASON -= 1
        cur_d1_df = prior_df[prior_df["home_team"].isin(d1_teams) & prior_df["away_team"].isin(d1_teams)].copy()
        cur_raw_cbb = api_get(CBBD_BASE, "/games", api_key, {"season": CBB_CURRENT_SEASON})
        prior_srs = None
    print(f"CBB D-I filter: kept {len(cur_d1_df):,} games for season {CBB_CURRENT_SEASON}.")

    all_ranks = compute_power_and_resume_rankings(
        cur_d1_df,
        hca_pts=3.0,
        margin_cap=22.0,
        sigma_pts=11.2,
        bench_power=11.0,
        ridge_lambda=0.6,
        prior_srs=prior_srs,
        prior_weight=3.0 if prior_srs is not None else 0.0,
        min_games=min(3, max(1, int(pd.concat([cur_d1_df["home_team"], cur_d1_df["away_team"]]).value_counts().median() // 2) if not cur_d1_df.empty else 1)),
        pace_target=68.0,
        ot_margin_cap=1.5,
    )
    d1_ranks = all_ranks[all_ranks["Team"].isin(d1_teams)].copy().reset_index(drop=True)
    d1_ranks["Rank"] = np.arange(1, len(d1_ranks) + 1)
    d1_ranks["Resume_Rank"] = d1_ranks["Resume_Score"].rank(ascending=False, method="min").astype(int)
    d1_ranks = attach_cbb_advanced_efficiency(d1_ranks, api_key)
    d1_ranks = apply_predictive_power_blend(d1_ranks, sport="cbb")
    cbb_postseason = extract_postseason_status(cur_raw_cbb, sport="cbb")
    if cbb_postseason:
        print(f"[info] CBB NCAA Tourney live tracking active: {len(cbb_postseason['alive'])} alive, {len(cbb_postseason['eliminated'])} eliminated.")
    d1_ranks = attach_championship_contenders(d1_ranks, sport="cbb", postseason_status=cbb_postseason)
    d1_ranks = attach_ap_poll(d1_ranks, fetch_cbb_ap_poll(api_key))
    d1_ranks = attach_rank_delta(d1_ranks, Path("data/cbb_rankings.csv"))
    top_games = build_top_upcoming_games(cur_raw_cbb, d1_ranks, sport="cbb", window_days=2, limit=15)
    return d1_ranks, rank_conferences(d1_ranks, min_teams=5), top_games, serialize_completed_games(cur_d1_df)


def make_demo_data() -> tuple[pd.DataFrame, pd.DataFrame, list[dict], list[dict], pd.DataFrame, pd.DataFrame, list[dict], list[dict]]:
    rng = np.random.default_rng(7)
    confs = ["SEC", "Big Ten", "Big 12", "ACC", "Big East"]
    cfb_teams = [(f"CFB Team {i:02d}", confs[i % 4]) for i in range(1, 33)]
    cbb_teams = [(f"CBB Team {i:02d}", confs[i % 5]) for i in range(1, 69)]

    def sim_games(team_list, n_games, spread_sd, base_pts):
        strength = {t: rng.normal(0, 11) for t, _ in team_list}
        rows = []
        for g in range(n_games):
            h, hc = team_list[rng.integers(len(team_list))]
            a, ac = team_list[rng.integers(len(team_list))]
            if h == a:
                continue
            m = strength[h] - strength[a] + 2.8 + rng.normal(0, spread_sd)
            hs = max(10, int(round(base_pts + m / 2)))
            as_ = max(7, int(round(base_pts - m / 2)))
            rows.append(
                {
                    "game_date": pd.Timestamp("2026-10-01") + pd.Timedelta(days=g % 55),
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

    cfb_sim = sim_games(cfb_teams, 260, 12.0, 28)
    cfb_r = compute_power_and_resume_rankings(
        cfb_sim, hca_pts=2.5, margin_cap=28.0, sigma_pts=13.5, bench_power=12.0, recency_half_life_days=120.0, min_games=3
    )
    cfb_r["Off_Eff"] = np.round(rng.normal(0.12, 0.14, len(cfb_r)), 3)
    cfb_r["Def_Eff"] = np.round(rng.normal(0.08, 0.12, len(cfb_r)), 3)
    cfb_r["Eff_Unit"] = "EPA/play"
    cfb_r["Off_Rank"] = cfb_r["Off_Eff"].rank(ascending=False, method="min").astype(int)
    cfb_r["Def_Rank"] = cfb_r["Def_Eff"].rank(ascending=True, method="min").astype(int)
    cfb_r = apply_predictive_power_blend(cfb_r, sport="cfb")
    cfb_r = attach_championship_contenders(cfb_r, sport="cfb")
    demo_cfb_ap = {r["Team"].lower(): int(np.clip(r["Rank"] + rng.integers(-6, 7), 1, 25)) for _, r in cfb_r.head(25).iterrows()}
    cfb_r = attach_ap_poll(cfb_r, demo_cfb_ap)
    cfb_r = attach_rank_delta(cfb_r, Path("data/cfb_rankings.csv"))

    cbb_sim = sim_games(cbb_teams, 540, 10.5, 72)
    cbb_sim["is_ot"] = (rng.random(len(cbb_sim)) < 0.06).astype(int)
    cbb_sim["game_pace"] = rng.normal(68.0, 4.0, len(cbb_sim))
    cbb_r = compute_power_and_resume_rankings(
        cbb_sim,
        hca_pts=3.0,
        margin_cap=22.0,
        sigma_pts=11.2,
        bench_power=11.0,
        min_games=3,
        pace_target=68.0,
        ot_margin_cap=1.5,
    )
    cbb_r["Off_Eff"] = np.round(rng.normal(109.0, 6.5, len(cbb_r)), 1)
    cbb_r["Def_Eff"] = np.round(rng.normal(101.0, 5.5, len(cbb_r)), 1)
    cbb_r["Eff_Unit"] = "AdjEff"
    cbb_r["Off_Rank"] = cbb_r["Off_Eff"].rank(ascending=False, method="min").astype(int)
    cbb_r["Def_Rank"] = cbb_r["Def_Eff"].rank(ascending=True, method="min").astype(int)
    cbb_r = apply_predictive_power_blend(cbb_r, sport="cbb")
    cbb_r = attach_championship_contenders(cbb_r, sport="cbb")
    demo_cbb_ap = {r["Team"].lower(): int(np.clip(r["Rank"] + rng.integers(-8, 9), 1, 25)) for _, r in cbb_r.head(25).iterrows()}
    cbb_r = attach_ap_poll(cbb_r, demo_cbb_ap)
    cbb_r = attach_rank_delta(cbb_r, Path("data/cbb_rankings.csv"))

    now_iso = datetime.now(ZoneInfo("America/New_York")).isoformat()
    demo_cfb_raw = [
        {"startDate": now_iso, "homeTeam": cfb_r.iloc[0]["Team"], "awayTeam": cfb_r.iloc[2]["Team"], "neutralSite": False},
        {"startDate": now_iso, "homeTeam": cfb_r.iloc[4]["Team"], "awayTeam": cfb_r.iloc[1]["Team"], "neutralSite": False},
    ]
    demo_cbb_raw = [
        {"startDate": now_iso, "homeTeam": cbb_r.iloc[1]["Team"], "awayTeam": cbb_r.iloc[0]["Team"], "neutralSite": True},
        {"startDate": now_iso, "homeTeam": cbb_r.iloc[12]["Team"], "awayTeam": cbb_r.iloc[3]["Team"], "neutralSite": False},
    ]
    cfb_up = build_top_upcoming_games(demo_cfb_raw, cfb_r, sport="cfb", window_days=7, limit=15)
    cbb_up = build_top_upcoming_games(demo_cbb_raw, cbb_r, sport="cbb", window_days=2, limit=15)
    return cfb_r, rank_conferences(cfb_r, min_teams=3), cfb_up, serialize_completed_games(cfb_sim), cbb_r, rank_conferences(cbb_r, min_teams=3), cbb_up, serialize_completed_games(cbb_sim)


def render_html(
    cfb_df: pd.DataFrame,
    cfb_conf: pd.DataFrame,
    cfb_up: list[dict],
    cbb_df: pd.DataFrame,
    cbb_conf: pd.DataFrame,
    cbb_up: list[dict],
    updated_label: str,
    cfb_games: list[dict] | None = None,
    cbb_games: list[dict] | None = None,
) -> str:
    payload = {
        "updated": updated_label,
        "cfb": cfb_df.to_dict(orient="records"),
        "cfb_conf": cfb_conf.to_dict(orient="records"),
        "cfb_up": cfb_up,
        "cfb_games": cfb_games or [],
        "cbb": cbb_df.to_dict(orient="records"),
        "cbb_conf": cbb_conf.to_dict(orient="records"),
        "cbb_up": cbb_up,
        "cbb_games": cbb_games or [],
    }
    data_json = json.dumps(payload, ensure_ascii=False)

    cfb_fav = cfb_df.sort_values(["Title_Prob", "Rank"], ascending=[False, True]).iloc[0] if not cfb_df.empty else {"Team": "—", "Record": "", "Title_Prob": 0, "Contender_Tier": ""}
    cbb_fav = cbb_df.sort_values(["Title_Prob", "Rank"], ascending=[False, True]).iloc[0] if not cbb_df.empty else {"Team": "—", "Record": "", "Title_Prob": 0, "Contender_Tier": ""}
    cfb_contenders = int(cfb_df["Contender_Tier"].isin(["Champion", "Title Favorite", "True Contender"]).sum())
    cbb_contenders = int(cbb_df["Contender_Tier"].isin(["Champion", "Title Favorite", "True Contender"]).sum())
    cfb_fav_href = f"#team/cfb/{quote(str(cfb_fav['Team']), safe='')}"
    cbb_fav_href = f"#team/cbb/{quote(str(cbb_fav['Team']), safe='')}"
    cfb_fav_lbl = "CFB National Champion" if cfb_fav.get("Contender_Tier") == "Champion" else "CFB Title Favorite (12-Team CFP)"
    cbb_fav_lbl = "CBB National Champion" if cbb_fav.get("Contender_Tier") == "Champion" else "CBB Title Favorite (64-Team Bracket)"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>College Football &amp; Basketball Power, Resume &amp; Championship Rankings</title>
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
      --up: #15803d;
      --down: #b91c1c;
      --gold-bg: #fef3c7;
      --gold-ink: #92400e;
      --green-bg: #dcfce7;
      --green-ink: #166534;
      --blue-bg: #dbeafe;
      --blue-ink: #1e40af;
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
        --up: #4ade80;
        --down: #f87171;
        --gold-bg: #451a03;
        --gold-ink: #fcd34d;
        --green-bg: #052e16;
        --green-ink: #86efac;
        --blue-bg: #172554;
        --blue-ink: #93c5fd;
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
    .wrap {{ max-width: 1420px; margin: 0 auto; padding: 24px 16px 56px; }}
    header {{ display: flex; justify-content: space-between; align-items: flex-end; flex-wrap: wrap; gap: 12px; margin-bottom: 20px; }}
    h1 {{ margin: 0; font-size: 1.75rem; letter-spacing: -0.02em; }}
    .sub {{ color: var(--muted); font-size: 0.9rem; margin-top: 4px; }}
    .badge {{
      background: var(--surface);
      border: 1px solid var(--border);
      padding: 6px 12px;
      border-radius: 999px;
      font-size: 0.82rem;
      color: var(--muted);
    }}
    .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 22px; }}
    .headlines {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 10px; margin-bottom: 18px; }}
    .hl-card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 11px 14px; }}
    .hl-label {{ font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
    .hl-val {{ font-size: 0.96rem; font-weight: 700; margin-top: 3px; }}
    .hl-sub {{ font-size: 0.8rem; color: var(--muted); margin-top: 1px; }}
    .kpi {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 14px 16px;
    }}
    .kpi-label {{ font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }}
    .kpi-val {{ font-size: 1.2rem; font-weight: 700; margin-top: 4px; }}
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
      font-size: 0.88rem;
    }}
    input[type="search"] {{ flex: 1; min-width: 190px; }}
    .table-wrap {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.82rem; }}
    th, td {{ padding: 7px 6px; text-align: left; border-bottom: 1px solid var(--border); white-space: nowrap; }}
    th {{ font-size: 0.70rem; text-transform: uppercase; letter-spacing: 0.03em; color: var(--muted); }}
    td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    .delta-up {{ color: var(--up); font-weight: 700; font-size: 0.78rem; margin-left: 4px; }}
    .delta-down {{ color: var(--down); font-weight: 700; font-size: 0.78rem; margin-left: 4px; }}
    .delta-flat {{ color: var(--muted); font-size: 0.76rem; margin-left: 4px; }}
    .pill {{ display: inline-block; padding: 2px 7px; border-radius: 999px; background: var(--surface-alt); font-size: 0.77rem; font-variant-numeric: tabular-nums; }}
    .tier-fav {{ display: inline-block; padding: 2px 8px; border-radius: 999px; background: var(--gold-bg); color: var(--gold-ink); font-size: 0.76rem; font-weight: 700; }}
    .tier-true {{ display: inline-block; padding: 2px 8px; border-radius: 999px; background: var(--green-bg); color: var(--green-ink); font-size: 0.76rem; font-weight: 700; }}
    .tier-dark {{ display: inline-block; padding: 2px 8px; border-radius: 999px; background: var(--blue-bg); color: var(--blue-ink); font-size: 0.76rem; font-weight: 600; }}
    .tier-champ {{ display: inline-block; padding: 2px 8px; border-radius: 999px; background: #fef08a; color: #854d0e; border: 1px solid #facc15; font-size: 0.76rem; font-weight: 800; }}
    .tier-long {{ display: inline-block; padding: 2px 8px; border-radius: 999px; background: var(--surface-alt); color: var(--muted); font-size: 0.76rem; }}
    .tier-elim {{ display: inline-block; padding: 2px 8px; border-radius: 999px; background: transparent; color: var(--muted); border: 1px solid var(--border); font-size: 0.74rem; opacity: 0.78; }}
    .bar-track {{ background: var(--surface-alt); height: 8px; border-radius: 999px; overflow: hidden; }}
    .bar-fill {{ height: 100%; border-radius: 999px; }}
    .chart-row {{ display: grid; grid-template-columns: 215px 1fr 60px; align-items: center; gap: 10px; margin-bottom: 7px; font-size: 0.85rem; }}
    .chart-label {{ overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
    .game-list {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 12px; }}
    .game-card {{ background: var(--surface-alt); border: 1px solid var(--border); border-radius: 12px; padding: 13px 15px; }}
    .game-top {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; font-size: 0.78rem; color: var(--muted); margin-bottom: 6px; }}
    .game-matchup {{ font-size: 0.96rem; font-weight: 700; margin-bottom: 6px; }}
    .game-meta {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; font-size: 0.82rem; color: var(--muted); }}
    .sim-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 16px; }}
    .sim-picker {{ display: flex; flex-direction: column; gap: 6px; }}
    .sim-picker label {{ font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); font-weight: 600; }}
    .sim-picker input[type="search"], .sim-picker select {{ width: 100%; min-width: 0; }}
    .sim-box {{ background: var(--surface-alt); border-radius: 12px; padding: 16px; }}
    .prob-bar {{ display: flex; height: 28px; border-radius: 8px; overflow: hidden; margin: 12px 0 10px; font-size: 0.82rem; font-weight: 700; color: #fff; }}
    .prob-seg {{ display: flex; align-items: center; justify-content: center; transition: width 0.2s ease; }}
    a.kpi {{ text-decoration: none; color: inherit; display: block; transition: transform 0.14s ease, border-color 0.14s ease, box-shadow 0.14s ease; cursor: pointer; }}
    a.kpi:hover {{ transform: translateY(-2px); border-color: var(--cfb); box-shadow: 0 6px 18px rgba(15, 23, 42, 0.08); }}
    .kpi-cta {{ font-size: 0.74rem; color: var(--cfb); font-weight: 600; margin-top: 6px; }}
    a.team-link {{ color: inherit; text-decoration: none; font-weight: 700; }}
    a.team-link:hover {{ color: var(--cfb); text-decoration: underline; }}
    .detail-page {{ display: none; }}
    .detail-page.active {{ display: block; }}
    .detail-topbar {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 16px; }}
    .back-btn {{ display: inline-flex; align-items: center; gap: 6px; padding: 7px 14px; border-radius: 10px; border: 1px solid var(--border); background: var(--surface); color: var(--text); text-decoration: none; font-size: 0.86rem; font-weight: 600; cursor: pointer; }}
    .back-btn:hover {{ border-color: var(--cfb); color: var(--cfb); }}
    .stat-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr)); gap: 10px; margin: 14px 0; }}
    .stat-box {{ background: var(--surface-alt); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }}
    .stat-lbl {{ font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); font-weight: 600; }}
    .stat-val {{ font-size: 1.15rem; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }}
    .stat-sub {{ font-size: 0.76rem; color: var(--muted); margin-top: 2px; }}
    .res-badge-w {{ display: inline-block; padding: 1px 7px; border-radius: 6px; background: var(--green-bg); color: var(--green-ink); font-weight: 700; font-size: 0.76rem; }}
    .res-badge-l {{ display: inline-block; padding: 1px 7px; border-radius: 6px; background: #fee2e2; color: #991b1b; font-weight: 700; font-size: 0.76rem; }}
    .contender-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 14px; }}
    .contender-card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 16px 18px; }}
    .contender-head {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 10px; }}
    .contender-title {{ font-size: 1.08rem; font-weight: 700; }}
    .mini-stats {{ display: flex; flex-wrap: wrap; gap: 8px 14px; font-size: 0.82rem; color: var(--text); padding: 8px 10px; background: var(--surface-alt); border-radius: 8px; margin-bottom: 10px; font-variant-numeric: tabular-nums; }}
    .resume-lines {{ font-size: 0.83rem; line-height: 1.5; color: var(--text); }}
    .resume-lines div {{ margin-bottom: 4px; }}
    .resume-muted {{ color: var(--muted); font-size: 0.8rem; }}
    footer {{ margin-top: 28px; text-align: center; color: var(--muted); font-size: 0.82rem; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>College Sports Power, Resume &amp; Title Rankings</h1>
        <div class="sub">Opponent-Adjusted SRS + Net Efficiency + Elo &middot; AP Poll Diff &middot; 2,000-Sim Title Odds</div>
      </div>
      <div class="badge">Last updated: {updated_label}</div>
    </header>

    <div class="kpis">
      <a class="kpi" href="{cfb_fav_href}">
        <div class="kpi-label">{cfb_fav_lbl}</div>
        <div class="kpi-val">{cfb_fav['Team']}</div>
        <div class="kpi-meta">{cfb_fav['Record']} &middot; {cfb_fav['Title_Prob']:.1f}% Title Odds</div>
        <div class="kpi-cta">View team stats &amp; resume &rarr;</div>
      </a>
      <a class="kpi" href="#contenders/cfb">
        <div class="kpi-label">CFB Real Title Contenders</div>
        <div class="kpi-val">{cfb_contenders} Teams</div>
        <div class="kpi-meta">Title Favorites + True Contenders</div>
        <div class="kpi-cta">View all contenders &amp; resumes &rarr;</div>
      </a>
      <a class="kpi" href="{cbb_fav_href}">
        <div class="kpi-label">{cbb_fav_lbl}</div>
        <div class="kpi-val">{cbb_fav['Team']}</div>
        <div class="kpi-meta">{cbb_fav['Record']} &middot; {cbb_fav['Title_Prob']:.1f}% Title Odds</div>
        <div class="kpi-cta">View team stats &amp; resume &rarr;</div>
      </a>
      <a class="kpi" href="#contenders/cbb">
        <div class="kpi-label">CBB Real Title Contenders</div>
        <div class="kpi-val">{cbb_contenders} Teams</div>
        <div class="kpi-meta">Title Favorites + True Contenders</div>
        <div class="kpi-cta">View all contenders &amp; resumes &rarr;</div>
      </a>
    </div>

    <section id="detail-view" class="detail-page"></section>
    <div id="main-dashboard">

    <div class="tabs" role="tablist">
      <button class="tab-btn active" data-tab="cfb">Football (FBS)</button>
      <button class="tab-btn" data-tab="cbb">Basketball (D-I)</button>
      <button class="tab-btn" data-tab="games">Top Games</button>
      <button class="tab-btn" data-tab="conf">Conference Rankings</button>
      <button class="tab-btn" data-tab="sim">Matchup Simulator</button>
    </div>

    <section id="panel-cfb" class="panel active">
      <div id="headlines-cfb" class="headlines"></div>
      <div class="card">
        <h3 style="margin-top:0;">{CFB_YEAR} College Football Top 25</h3>
        <div id="chart-cfb"></div>
      </div>
      <div class="card">
        <div class="controls">
          <input id="search-cfb" type="search" placeholder="Search FBS team..." />
          <select id="sort-cfb">
            <option value="power">Sort: Power Rank</option>
            <option value="title">Sort: Title Odds %</option>
            <option value="resume">Sort: Resume Rank (SOR)</option>
            <option value="ap">Sort: AP Poll Rank</option>
            <option value="ap_diff">Sort: Most Underrated vs. AP</option>
            <option value="off">Sort: Offense Rank</option>
            <option value="def">Sort: Defense Rank</option>
            <option value="elo">Sort: Elo Rating</option>
          </select>
          <select id="tier-cfb">
            <option value="">All Tiers</option>
            <option value="contenders">Real Title Contenders Only</option>
            <option value="Title Favorite">Title Favorites</option>
            <option value="True Contender">True Contenders</option>
            <option value="Dark Horse">Dark Horses</option>
          </select>
          <select id="conf-cfb"><option value="">All Conferences</option></select>
          <select id="limit-cfb"><option value="25">Top 25</option><option value="50">Top 50</option><option value="999">All Teams</option></select>
        </div>
        <div class="table-wrap"><table id="table-cfb"></table></div>
      </div>
    </section>

    <section id="panel-cbb" class="panel">
      <div id="headlines-cbb" class="headlines"></div>
      <div class="card">
        <h3 style="margin-top:0;">{CBB_CURRENT_SEASON - 1}–{str(CBB_CURRENT_SEASON)[-2:]} Men's College Basketball Top 25</h3>
        <div id="chart-cbb"></div>
      </div>
      <div class="card">
        <div class="controls">
          <input id="search-cbb" type="search" placeholder="Search D-I team..." />
          <select id="sort-cbb">
            <option value="power">Sort: Power Rank</option>
            <option value="title">Sort: Title Odds %</option>
            <option value="resume">Sort: Resume Rank (SOR)</option>
            <option value="ap">Sort: AP Poll Rank</option>
            <option value="ap_diff">Sort: Most Underrated vs. AP</option>
            <option value="off">Sort: Offense Rank</option>
            <option value="def">Sort: Defense Rank</option>
            <option value="elo">Sort: Elo Rating</option>
          </select>
          <select id="tier-cbb">
            <option value="">All Tiers</option>
            <option value="contenders">Real Title Contenders Only</option>
            <option value="Title Favorite">Title Favorites</option>
            <option value="True Contender">True Contenders</option>
            <option value="Dark Horse">Dark Horses</option>
          </select>
          <select id="conf-cbb"><option value="">All Conferences</option></select>
          <select id="limit-cbb"><option value="25">Top 25</option><option value="68">Top 68 (Tourney Field)</option><option value="999">All Teams</option></select>
        </div>
        <div class="table-wrap"><table id="table-cbb"></table></div>
      </div>
    </section>

    <section id="panel-games" class="panel">
      <div class="card">
        <h3 style="margin-top:0;">Top Upcoming College Football Games (Next 7 Days)</h3>
        <div id="games-cfb"></div>
      </div>
      <div class="card">
        <h3 style="margin-top:0;">Top Upcoming College Basketball Games (Next 48 Hours)</h3>
        <div id="games-cbb"></div>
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
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:14px;">
          <h3 style="margin:0;">Head-to-Head Matchup Simulator</h3>
          <div style="display:flex;gap:8px;flex-wrap:wrap;">
            <select id="sim-sport">
              <option value="cfb">College Football (FBS)</option>
              <option value="cbb">College Basketball (D-I)</option>
            </select>
            <select id="sim-venue">
              <option value="home">Home Team Hosts</option>
              <option value="neutral">Neutral Site</option>
            </select>
          </div>
        </div>
        <div class="sim-grid">
          <div class="sim-picker">
            <label for="sim-home-search">Home Team</label>
            <input id="sim-home-search" type="search" placeholder="Search home team..." />
            <select id="sim-home"></select>
          </div>
          <div class="sim-picker">
            <label for="sim-away-search">Away Team</label>
            <input id="sim-away-search" type="search" placeholder="Search away team..." />
            <select id="sim-away"></select>
          </div>
        </div>
        <div id="sim-output" class="sim-box"></div>
      </div>
    </section>

    </div>

    <footer>
      Data powered by CollegeFootballData.com &amp; CollegeBasketballData.com &middot; Updated daily at 9:00 AM ET via GitHub Actions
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
    function fmtSigned(v, d = 2) {{ return (v >= 0 ? "+" : "") + Number(v).toFixed(d); }}
    function deltaHtml(lbl) {{
      if (!lbl || lbl === "—") return `<span class="delta-flat">—</span>`;
      if (lbl.startsWith("↑")) return `<span class="delta-up">${{lbl}}</span>`;
      if (lbl.startsWith("↓")) return `<span class="delta-down">${{lbl}}</span>`;
      return `<span class="delta-flat">${{lbl}}</span>`;
    }}
    function tierHtml(tier) {{
      if (tier === "Champion") return `<span class="tier-champ">Champion</span>`;
      if (tier === "Title Favorite") return `<span class="tier-fav">Title Favorite</span>`;
      if (tier === "True Contender") return `<span class="tier-true">True Contender</span>`;
      if (tier === "Dark Horse") return `<span class="tier-dark">Dark Horse</span>`;
      if (tier === "Eliminated") return `<span class="tier-elim">Eliminated</span>`;
      return `<span class="tier-long">Longshot</span>`;
    }}

    function renderBarChart(containerId, rows, colorVar, sport) {{
      const top = rows.slice(0, 25);
      const maxVal = Math.max(...top.map(r => Math.max(0.1, r.Power_Rating)), 1);
      document.getElementById(containerId).innerHTML = top.map(r => {{
        const pct = Math.max(2, (Math.max(0, r.Power_Rating) / maxVal) * 100);
        return `<div class="chart-row">
          <div class="chart-label">#${{r.Rank}} <a class="team-link" href="#team/${{sport}}/${{encodeURIComponent(r.Team)}}">${{r.Team}}</a> <span style="color:var(--muted)">(${{r.Record}})</span>${{deltaHtml(r.Rank_Delta_Label)}}</div>
          <div class="bar-track"><div class="bar-fill" style="width:${{pct.toFixed(1)}}%;background:${{colorVar}};"></div></div>
          <div style="text-align:right;font-variant-numeric:tabular-nums;">${{fmtSigned(r.Power_Rating)}}</div>
        </div>`;
      }}).join("");
    }}

    function renderTeamTable(sport, colorVar) {{
      const rows = [...DATA[sport]];
      const q = document.getElementById(`search-${{sport}}`).value.trim().toLowerCase();
      const sortMode = document.getElementById(`sort-${{sport}}`).value;
      const tierFilter = document.getElementById(`tier-${{sport}}`).value;
      const conf = document.getElementById(`conf-${{sport}}`).value;
      const limit = parseInt(document.getElementById(`limit-${{sport}}`).value, 10);

      if (sortMode === "title") rows.sort((a, b) => b.Title_Prob - a.Title_Prob || a.Rank - b.Rank);
      else if (sortMode === "resume") rows.sort((a, b) => a.Resume_Rank - b.Resume_Rank || a.Rank - b.Rank);
      else if (sortMode === "ap") rows.sort((a, b) => (a.AP_Rank || 999) - (b.AP_Rank || 999) || a.Rank - b.Rank);
      else if (sortMode === "ap_diff") rows.sort((a, b) => (b.vs_AP || -99) - (a.vs_AP || -99) || a.Rank - b.Rank);
      else if (sortMode === "off") rows.sort((a, b) => a.Off_Rank - b.Off_Rank || a.Rank - b.Rank);
      else if (sortMode === "def") rows.sort((a, b) => a.Def_Rank - b.Def_Rank || a.Rank - b.Rank);
      else if (sortMode === "elo") rows.sort((a, b) => b.Elo - a.Elo || a.Rank - b.Rank);
      else rows.sort((a, b) => a.Rank - b.Rank);

      const filtered = rows.filter(r => {{
        const matchText = !q || r.Team.toLowerCase().includes(q) || r.Conf.toLowerCase().includes(q);
        const matchConf = !conf || r.Conf === conf;
        const matchTier = !tierFilter || (tierFilter === "contenders" ? (r.Contender_Tier === "Champion" || r.Contender_Tier === "Title Favorite" || r.Contender_Tier === "True Contender") : r.Contender_Tier === tierFilter);
        return matchText && matchConf && matchTier;
      }}).slice(0, limit);

      const effLabel = rows.length ? rows[0].Eff_Unit : "Eff";
      const isEpa = effLabel === "EPA/play";
      const fmtEff = v => isEpa ? fmtSigned(v, 3) : Number(v).toFixed(1);

      const vsApHtml = (v, lbl) => {{
        if (!lbl || lbl === "—" || lbl === "0") return `<span class="delta-flat">${{lbl || "—"}}</span>`;
        if (v > 0) return `<span class="delta-up">${{lbl}}</span>`;
        return `<span class="delta-down">${{lbl}}</span>`;
      }};
      const shortConf = c => ({{
        "FBS Independents": "Ind.",
        "Conference USA": "C-USA",
        "Mountain West": "MWC",
        "Mid-American": "MAC",
        "American Athletic": "AAC",
        "Missouri Valley": "MVC",
        "Atlantic 10": "A-10",
      }}[c] || c);
      const head = `<thead><tr>
        <th title="Power Rank">Rk</th><th title="Resume Rank (Strength of Record)">Res</th><th title="AP Top 25 Poll">AP</th><th title="Model vs. AP Poll">vs AP</th>
        <th>Team</th><th title="Championship Contender Tier">Tier</th><th class="num" title="Simulated Title Odds">Title %</th>
        <th>Conf</th><th>Rec</th><th class="num" title="Composite Power Rating">Pwr</th><th class="num" title="Strength of Schedule">SOS</th>
        <th class="num" title="Offense (${{effLabel}})">Off</th><th class="num" title="Defense (${{effLabel}})">Def</th><th class="num">Elo</th>
      </tr></thead>`;
      const body = filtered.map(r => `<tr>
        <td><strong>#${{r.Rank}}</strong>${{deltaHtml(r.Rank_Delta_Label)}}</td>
        <td><span class="pill">#${{r.Resume_Rank}}</span></td>
        <td>${{r.AP_Rank ? `<span class="pill">#${{r.AP_Rank}}</span>` : `<span style="color:var(--muted)">UR</span>`}}</td>
        <td>${{vsApHtml(r.vs_AP, r.vs_AP_Label)}}</td>
        <td><a class="team-link" href="#team/${{sport}}/${{encodeURIComponent(r.Team)}}">${{r.Team}}</a></td>
        <td>${{tierHtml(r.Contender_Tier)}}</td>
        <td class="num"><strong>${{r.Title_Prob > 0 ? Number(r.Title_Prob).toFixed(1) + "%" : "—"}}</strong></td>
        <td style="color:var(--muted)" title="${{r.Conf}}">${{shortConf(r.Conf)}}</td>
        <td>${{r.Record}}</td>
        <td class="num"><strong>${{fmtSigned(r.Power_Rating)}}</strong></td>
        <td class="num">${{fmtSigned(r.SOS)}}</td>
        <td class="num">${{fmtEff(r.Off_Eff)}} <span style="color:var(--muted)">(#${{r.Off_Rank}})</span></td>
        <td class="num">${{fmtEff(r.Def_Eff)}} <span style="color:var(--muted)">(#${{r.Def_Rank}})</span></td>
        <td class="num">${{Number(r.Elo).toFixed(1)}}</td>
      </tr>`).join("");
      document.getElementById(`table-${{sport}}`).innerHTML = head + `<tbody>${{body}}</tbody>`;
    }}

    function renderConfTable(tableId, rows) {{
      const head = `<thead><tr>
        <th>Rank</th><th>Conference</th><th class="num">Teams</th>
        <th class="num">Avg Power</th><th class="num">Median Power</th>
        <th class="num">Top 25 Teams</th><th class="num">Combined Title %</th><th>Top Team</th>
      </tr></thead>`;
      const body = rows.map(r => `<tr>
        <td><strong>#${{r.Conf_Rank}}</strong></td>
        <td><strong>${{r.Conference}}</strong></td>
        <td class="num">${{r.Teams}}</td>
        <td class="num"><strong>${{fmtSigned(r.Avg_Power)}}</strong></td>
        <td class="num">${{fmtSigned(r.Median_Power)}}</td>
        <td class="num">${{r.Top25_Count}}</td>
        <td class="num"><strong>${{Number(r.Title_Odds_Sum).toFixed(1)}}%</strong></td>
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

    function filterSimSelect(selectId, query, defaultIndex = 0) {{
      const sport = document.getElementById("sim-sport").value;
      const rows = DATA[sport];
      const sel = document.getElementById(selectId);
      const prev = sel.value;
      const q = (query || "").trim().toLowerCase();
      const matches = q
        ? rows.filter(r => r.Team.toLowerCase().includes(q) || r.Conf.toLowerCase().includes(q))
        : rows;

      if (!matches.length) {{
        sel.innerHTML = `<option value="">No matching teams</option>`;
        return;
      }}
      sel.innerHTML = matches.map(r => `<option value="${{r.Team}}">#${{r.Rank}} ${{r.Team}} (${{r.Record}})</option>`).join("");
      if (!q && prev && matches.some(r => r.Team === prev)) {{
        sel.value = prev;
      }} else if (!q && matches.length > defaultIndex) {{
        sel.selectedIndex = defaultIndex;
      }} else {{
        sel.selectedIndex = 0;
      }}
    }}

    function populateSimTeams() {{
      document.getElementById("sim-home-search").value = "";
      document.getElementById("sim-away-search").value = "";
      filterSimSelect("sim-home", "", 0);
      filterSimSelect("sim-away", "", 1);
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
        <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:12px;font-size:0.85rem;color:var(--muted);">
          <span><strong>${{h.Team}}</strong>: ${{tierHtml(h.Contender_Tier)}} (${{h.Title_Prob}}%) &middot; Power #${{h.Rank}} &middot; Off #${{h.Off_Rank}} / Def #${{h.Def_Rank}} &middot; Elo ${{Number(h.Elo).toFixed(1)}}</span>
          <span><strong>${{a.Team}}</strong>: ${{tierHtml(a.Contender_Tier)}} (${{a.Title_Prob}}%) &middot; Power #${{a.Rank}} &middot; Off #${{a.Off_Rank}} / Def #${{a.Def_Rank}} &middot; Elo ${{Number(a.Elo).toFixed(1)}}</span>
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

    function teamLinkHtml(sport, name) {{
      return `<a class="team-link" href="#team/${{sport}}/${{encodeURIComponent(name)}}">${{name}}</a>`;
    }}

    function renderHeadlines(sport) {{
      const rows = DATA[sport];
      if (!rows || !rows.length) return;
      const top50 = rows.slice(0, 50);
      const riser = [...top50].sort((a, b) => (b.Rank_Delta || 0) - (a.Rank_Delta || 0))[0];
      const faller = [...top50].sort((a, b) => (a.Rank_Delta || 0) - (b.Rank_Delta || 0))[0];
      const apPool = rows.filter(r => r.AP_Rank !== null && r.AP_Rank !== undefined);
      const under = [...rows.slice(0, 25)].sort((a, b) => (b.vs_AP || 0) - (a.vs_AP || 0))[0];
      const over = apPool.length ? [...apPool].sort((a, b) => (a.vs_AP || 0) - (b.vs_AP || 0))[0] : null;

      const riserVal = riser && riser.Rank_Delta > 0 ? `${{teamLinkHtml(sport, riser.Team)}} <span class="delta-up">↑${{riser.Rank_Delta}}</span>` : "No recent movement";
      const riserSub = riser && riser.Rank_Delta > 0 ? `Now #${{riser.Rank}} (${{riser.Record}})` : "Most recent rank change";
      const fallerVal = faller && faller.Rank_Delta < 0 ? `${{teamLinkHtml(sport, faller.Team)}} <span class="delta-down">↓${{Math.abs(faller.Rank_Delta)}}</span>` : "No recent movement";
      const fallerSub = faller && faller.Rank_Delta < 0 ? `Now #${{faller.Rank}} (${{faller.Record}})` : "Most recent rank change";
      const underVal = under && under.vs_AP > 0 ? `${{teamLinkHtml(sport, under.Team)}} <span class="delta-up">${{under.vs_AP_Label}}</span>` : "Aligned with AP";
      const underSub = under ? `Model #${{under.Rank}} vs. AP ${{under.AP_Rank ? "#" + under.AP_Rank : "UR"}}` : "";
      const overVal = over && over.vs_AP < 0 ? `${{teamLinkHtml(sport, over.Team)}} <span class="delta-down">${{over.vs_AP_Label}}</span>` : "Aligned with AP";
      const overSub = over ? `Model #${{over.Rank}} vs. AP #${{over.AP_Rank}}` : "No AP Poll loaded";

      document.getElementById(`headlines-${{sport}}`).innerHTML = `
        <div class="hl-card"><div class="hl-label">Biggest Riser</div><div class="hl-val">${{riserVal}}</div><div class="hl-sub">${{riserSub}}</div></div>
        <div class="hl-card"><div class="hl-label">Biggest Faller</div><div class="hl-val">${{fallerVal}}</div><div class="hl-sub">${{fallerSub}}</div></div>
        <div class="hl-card"><div class="hl-label">Most Underrated vs. AP</div><div class="hl-val">${{underVal}}</div><div class="hl-sub">${{underSub}}</div></div>
        <div class="hl-card"><div class="hl-label">Most Overrated vs. AP</div><div class="hl-val">${{overVal}}</div><div class="hl-sub">${{overSub}}</div></div>`;
    }}

    ["cfb", "cbb"].forEach(s => {{
      const col = s === "cfb" ? "var(--cfb)" : "var(--cbb)";
      populateConfDropdown(s);
      renderHeadlines(s);
      renderBarChart(`chart-${{s}}`, DATA[s], col, s);
      renderTeamTable(s, col);
      document.getElementById(`search-${{s}}`).addEventListener("input", () => renderTeamTable(s, col));
      document.getElementById(`sort-${{s}}`).addEventListener("change", () => renderTeamTable(s, col));
      document.getElementById(`tier-${{s}}`).addEventListener("change", () => renderTeamTable(s, col));
      document.getElementById(`conf-${{s}}`).addEventListener("change", () => renderTeamTable(s, col));
      document.getElementById(`limit-${{s}}`).addEventListener("change", () => renderTeamTable(s, col));
    }});
    function renderTopGames(containerId, games, emptyMsg) {{
      const el = document.getElementById(containerId);
      if (!games || !games.length) {{
        el.innerHTML = `<div style="color:var(--muted);font-size:0.9rem;">${{emptyMsg}}</div>`;
        return;
      }}
      el.innerHTML = `<div class="game-list">` + games.map(g => {{
        const tagBadge = g.tag === "Top-25 Clash"
          ? `<span class="tier-fav">Top-25 Clash</span>`
          : (g.tag === "Upset Watch" ? `<span class="tier-true">Upset Watch</span>` : (g.tag ? `<span class="tier-dark">${{g.tag}}</span>` : ""));
        const sep = g.neutral ? "vs." : "@";
        return `<div class="game-card">
          <div class="game-top">
            <span>${{g.date_label}}</span>
            <span>${{tagBadge}} <span class="pill">Watch ${{g.watch_score}}</span></span>
          </div>
          <div class="game-matchup">#${{g.away_rank}} ${{g.away_team}} <span style="color:var(--muted);font-weight:400;">(${{g.away_rec}})</span> ${{sep}} #${{g.home_rank}} ${{g.home_team}} <span style="color:var(--muted);font-weight:400;">(${{g.home_rec}})</span></div>
          <div class="prob-bar" style="height:20px;margin:6px 0 6px;font-size:0.74rem;">
            <div class="prob-seg" style="width:${{g.away_prob}}%;background:var(--cbb);">${{g.away_prob.toFixed(0)}}%</div>
            <div class="prob-seg" style="width:${{g.home_prob}}%;background:var(--cfb);">${{g.home_prob.toFixed(0)}}%</div>
          </div>
          <div class="game-meta">
            <span>Proj: <strong>${{g.fav_team}} -${{g.proj_margin}}</strong></span>
            <span>${{g.neutral ? "Neutral Site" : "Home: " + g.home_team}}</span>
          </div>
        </div>`;
      }}).join("") + `</div>`;
    }}

    renderTopGames("games-cfb", DATA.cfb_up, "No upcoming FBS games in the next 7 days.");
    renderTopGames("games-cbb", DATA.cbb_up, "No upcoming D-I basketball games in the next 48 hours.");
    renderConfTable("table-cfb-conf", DATA.cfb_conf);
    renderConfTable("table-cbb-conf", DATA.cbb_conf);

    document.getElementById("sim-sport").addEventListener("change", populateSimTeams);
    document.getElementById("sim-home-search").addEventListener("input", e => {{
      filterSimSelect("sim-home", e.target.value, 0);
      updateSim();
    }});
    document.getElementById("sim-away-search").addEventListener("input", e => {{
      filterSimSelect("sim-away", e.target.value, 1);
      updateSim();
    }});
    document.getElementById("sim-home").addEventListener("change", updateSim);
    document.getElementById("sim-away").addEventListener("change", updateSim);
    document.getElementById("sim-venue").addEventListener("change", updateSim);
    populateSimTeams();

    function buildTeamResume(sport, teamName) {{
      const rows = DATA[sport] || [];
      const games = DATA[`${{sport}}_games`] || [];
      const rankMap = new Map(rows.map(r => [r.Team, r]));
      const log = [];
      let t25W = 0, t25L = 0, t50W = 0, t50L = 0;
      let homeW = 0, homeL = 0, awayW = 0, awayL = 0, neuW = 0, neuL = 0;
      let pfSum = 0, paSum = 0;

      for (const g of games) {{
        if (g.h !== teamName && g.a !== teamName) continue;
        const isHome = g.h === teamName;
        const opp = isHome ? g.a : g.h;
        const pf = isHome ? g.hs : g.as;
        const pa = isHome ? g.as : g.hs;
        const win = pf > pa;
        const site = g.n ? "Neutral" : (isHome ? "Home" : "Away");
        const oppObj = rankMap.get(opp);
        const oppRank = oppObj ? oppObj.Rank : null;
        pfSum += pf;
        paSum += pa;
        if (site === "Home") {{ win ? homeW++ : homeL++; }}
        else if (site === "Away") {{ win ? awayW++ : awayL++; }}
        else {{ win ? neuW++ : neuL++; }}
        if (oppRank && oppRank <= 25) {{ win ? t25W++ : t25L++; }}
        if (oppRank && oppRank <= 50) {{ win ? t50W++ : t50L++; }}
        log.push({{ d: g.d, opp, oppRank, site, pf, pa, win, margin: pf - pa }});
      }}

      const wins = log.filter(x => x.win).sort((a, b) => (a.oppRank || 999) - (b.oppRank || 999) || b.margin - a.margin);
      const losses = log.filter(x => !x.win).sort((a, b) => (b.oppRank || 999) - (a.oppRank || 999) || a.margin - b.margin);
      const gp = log.length;
      return {{
        log, wins, losses,
        t25: `${{t25W}}-${{t25L}}`,
        t50: `${{t50W}}-${{t50L}}`,
        home: `${{homeW}}-${{homeL}}`,
        away: `${{awayW}}-${{awayL}}`,
        neutral: `${{neuW}}-${{neuL}}`,
        ppg: gp ? (pfSum / gp).toFixed(1) : "—",
        papg: gp ? (paSum / gp).toFixed(1) : "—",
      }};
    }}

    function fmtOppChip(sport, g) {{
      const rk = g.oppRank ? `#${{g.oppRank}} ` : "";
      const siteTag = g.site === "Away" ? "at " : (g.site === "Neutral" ? "vs " : "");
      return `${{siteTag}}${{rk}}${{teamLinkHtml(sport, g.opp)}} (${{g.pf}}-${{g.pa}})`;
    }}

    function renderTeamPage(sport, teamName) {{
      const rows = DATA[sport] || [];
      const t = rows.find(r => r.Team === teamName);
      const el = document.getElementById("detail-view");
      if (!t) {{
        el.innerHTML = `<div class="card"><div class="detail-topbar"><a class="back-btn" href="#">&larr; Back to Rankings</a></div><p>Team not found.</p></div>`;
        return;
      }}
      const res = buildTeamResume(sport, t.Team);
      const isEpa = t.Eff_Unit === "EPA/play";
      const fmtEff = v => isEpa ? fmtSigned(v, 3) : Number(v).toFixed(1);
      const sportLabel = sport === "cfb" ? "College Football (FBS)" : "Men's College Basketball (D-I)";

      const bestWinsHtml = res.wins.length
        ? res.wins.slice(0, 4).map(g => fmtOppChip(sport, g)).join(" &middot; ")
        : `<span class="resume-muted">None recorded</span>`;
      const lossesHtml = res.losses.length
        ? res.losses.map(g => fmtOppChip(sport, g)).join(" &middot; ")
        : `<span class="resume-muted">Undefeated</span>`;

      const schedRows = res.log.map(g => `<tr>
        <td>${{g.d}}</td>
        <td><span class="${{g.win ? "res-badge-w" : "res-badge-l"}}">${{g.win ? "W" : "L"}}</span> <strong>${{g.pf}}-${{g.pa}}</strong> <span class="resume-muted">(${{g.margin > 0 ? "+" : ""}}${{g.margin}})</span></td>
        <td>${{g.oppRank ? `<span class="pill">#${{g.oppRank}}</span> ` : ""}}${{g.oppRank ? teamLinkHtml(sport, g.opp) : g.opp}}</td>
        <td style="color:var(--muted)">${{g.site}}</td>
      </tr>`).join("");

      el.innerHTML = `
        <div class="detail-topbar">
          <a class="back-btn" href="#">&larr; Back to Rankings</a>
          <a class="back-btn" href="#contenders/${{sport}}">View All ${{sport.toUpperCase()}} Contenders &rarr;</a>
        </div>
        <div class="card">
          <div class="contender-head">
            <div>
              <div style="font-size:0.78rem;color:var(--muted);text-transform:uppercase;letter-spacing:0.04em;font-weight:600;">${{sportLabel}} &middot; ${{t.Conf}}</div>
              <h2 style="margin:4px 0 0;font-size:1.45rem;">${{t.Team}} <span style="font-weight:500;color:var(--muted);font-size:1.05rem;">(${{t.Record}})</span></h2>
            </div>
            <div style="display:flex;align-items:center;gap:10px;">
              ${{tierHtml(t.Contender_Tier)}}
              <span style="font-size:1.15rem;font-weight:800;">${{t.Title_Prob > 0 ? Number(t.Title_Prob).toFixed(1) + "% Title Odds" : "0.0% Title Odds"}}</span>
            </div>
          </div>

          <div class="stat-grid">
            <div class="stat-box"><div class="stat-lbl">Power Rank</div><div class="stat-val">#${{t.Rank}}${{deltaHtml(t.Rank_Delta_Label)}}</div><div class="stat-sub">Rating ${{fmtSigned(t.Power_Rating)}}</div></div>
            <div class="stat-box"><div class="stat-lbl">Resume (SOR)</div><div class="stat-val">#${{t.Resume_Rank}}</div><div class="stat-sub">vs. Top-25 Benchmark</div></div>
            <div class="stat-box"><div class="stat-lbl">AP Poll</div><div class="stat-val">${{t.AP_Rank ? "#" + t.AP_Rank : "UR"}}</div><div class="stat-sub">vs. AP: ${{t.vs_AP_Label || "—"}}</div></div>
            <div class="stat-box"><div class="stat-lbl">SOS</div><div class="stat-val">${{fmtSigned(t.SOS)}}</div><div class="stat-sub">Opponent Strength</div></div>
            <div class="stat-box"><div class="stat-lbl">Offense</div><div class="stat-val">${{fmtEff(t.Off_Eff)}}</div><div class="stat-sub">Rank #${{t.Off_Rank}} (${{t.Eff_Unit}})</div></div>
            <div class="stat-box"><div class="stat-lbl">Defense</div><div class="stat-val">${{fmtEff(t.Def_Eff)}}</div><div class="stat-sub">Rank #${{t.Def_Rank}} (${{t.Eff_Unit}})</div></div>
            <div class="stat-box"><div class="stat-lbl">Elo Rating</div><div class="stat-val">${{Number(t.Elo).toFixed(1)}}</div><div class="stat-sub">Avg Score ${{res.ppg}}–${{res.papg}}</div></div>
            <div class="stat-box"><div class="stat-lbl">vs. Top 25 / 50</div><div class="stat-val">${{res.t25}}</div><div class="stat-sub">Top 50: ${{res.t50}} &middot; H ${{res.home}} / A ${{res.away}}</div></div>
          </div>

          <div class="resume-lines" style="margin-top:12px;padding:12px 14px;background:var(--surface-alt);border-radius:10px;">
            <div><strong>Best Wins:</strong> ${{bestWinsHtml}}</div>
            <div><strong>Losses:</strong> ${{lossesHtml}}</div>
          </div>
        </div>

        <div class="card">
          <h3 style="margin-top:0;">Full Season Schedule &amp; Results (${{res.log.length}} Games)</h3>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Date</th><th>Result</th><th>Opponent (Power Rank)</th><th>Site</th></tr></thead>
              <tbody>${{schedRows || '<tr><td colspan="4" style="color:var(--muted)">No completed games recorded.</td></tr>'}}</tbody>
            </table>
          </div>
        </div>`;
    }}

    function renderContendersPage(sport, showAllOdds = false) {{
      const rows = DATA[sport] || [];
      const real = rows.filter(r => r.Contender_Tier === "Champion" || r.Contender_Tier === "Title Favorite" || r.Contender_Tier === "True Contender");
      const allLive = rows.filter(r => Number(r.Title_Prob) > 0);
      const pool = (showAllOdds ? allLive : (real.length ? real : allLive))
        .sort((a, b) => b.Title_Prob - a.Title_Prob || a.Rank - b.Rank);
      const sportLabel = sport === "cfb" ? "College Football (FBS)" : "Men's College Basketball (D-I)";
      const otherSport = sport === "cfb" ? "cbb" : "cfb";

      const cards = pool.map(t => {{
        const res = buildTeamResume(sport, t.Team);
        const isEpa = t.Eff_Unit === "EPA/play";
        const fmtEff = v => isEpa ? fmtSigned(v, 3) : Number(v).toFixed(1);
        const bestWins = res.wins.length ? res.wins.slice(0, 3).map(g => fmtOppChip(sport, g)).join(" &middot; ") : "None";
        const losses = res.losses.length ? res.losses.map(g => fmtOppChip(sport, g)).join(" &middot; ") : "Undefeated";
        return `<div class="contender-card">
          <div class="contender-head">
            <div class="contender-title">#${{t.Rank}} ${{teamLinkHtml(sport, t.Team)}} <span style="color:var(--muted);font-weight:500;font-size:0.9rem;">(${{t.Record}} &middot; ${{shortConf(t.Conf)}})</span></div>
            <div style="display:flex;align-items:center;gap:8px;">
              ${{tierHtml(t.Contender_Tier)}}
              <strong>${{Number(t.Title_Prob).toFixed(1)}}%</strong>
            </div>
          </div>
          <div class="mini-stats">
            <span>Pwr <strong>${{fmtSigned(t.Power_Rating)}}</strong></span>
            <span>Res <strong>#${{t.Resume_Rank}}</strong></span>
            <span>AP <strong>${{t.AP_Rank ? "#" + t.AP_Rank : "UR"}}</strong></span>
            <span>SOS <strong>${{fmtSigned(t.SOS)}}</strong></span>
            <span>Off <strong>#${{t.Off_Rank}}</strong> (${{fmtEff(t.Off_Eff)}})</span>
            <span>Def <strong>#${{t.Def_Rank}}</strong> (${{fmtEff(t.Def_Eff)}})</span>
            <span>Elo <strong>${{Number(t.Elo).toFixed(0)}}</strong></span>
          </div>
          <div class="resume-lines">
            <div><strong>vs. Top 25:</strong> ${{res.t25}} &middot; <strong>vs. Top 50:</strong> ${{res.t50}} &middot; <span class="resume-muted">H ${{res.home}} / A ${{res.away}} / N ${{res.neutral}}</span></div>
            <div><strong>Best Wins:</strong> ${{bestWins}}</div>
            <div><strong>Losses:</strong> ${{losses}}</div>
            <div style="margin-top:8px;"><a class="team-link" style="font-size:0.82rem;color:var(--cfb);" href="#team/${{sport}}/${{encodeURIComponent(t.Team)}}">Full Stats &amp; Game Log &rarr;</a></div>
          </div>
        </div>`;
      }}).join("");

      const el = document.getElementById("detail-view");
      el.innerHTML = `
        <div class="detail-topbar">
          <div style="display:flex;gap:8px;flex-wrap:wrap;">
            <a class="back-btn" href="#">&larr; Back to Rankings</a>
            <a class="back-btn" href="#contenders/${{otherSport}}">Switch to ${{otherSport.toUpperCase()}} Contenders</a>
          </div>
          <div style="display:flex;gap:8px;flex-wrap:wrap;">
            <button class="back-btn" id="btn-contenders-real" style="${{!showAllOdds ? "border-color:var(--cfb);color:var(--cfb);" : ""}}">Real Contenders (${{real.length}})</button>
            <button class="back-btn" id="btn-contenders-all" style="${{showAllOdds ? "border-color:var(--cfb);color:var(--cfb);" : ""}}">All Live Odds (${{allLive.length}})</button>
          </div>
        </div>
        <div class="card">
          <h2 style="margin:0 0 6px;">${{sportLabel}} Title Contenders &mdash; Stats &amp; Resumes</h2>
          <div style="color:var(--muted);font-size:0.86rem;margin-bottom:14px;">Click any team name for its complete game-by-game schedule and efficiency profile.</div>
          <div class="contender-grid">${{cards || '<p style="color:var(--muted)">No active contenders found.</p>'}}</div>
        </div>`;

      document.getElementById("btn-contenders-real").addEventListener("click", () => renderContendersPage(sport, false));
      document.getElementById("btn-contenders-all").addEventListener("click", () => renderContendersPage(sport, true));
    }}

    function handleRoute() {{
      const hash = window.location.hash || "";
      const mainDash = document.getElementById("main-dashboard");
      const detail = document.getElementById("detail-view");
      if (hash.startsWith("#team/")) {{
        const parts = hash.slice(6).split("/");
        const sport = parts[0];
        const teamName = decodeURIComponent(parts.slice(1).join("/"));
        mainDash.style.display = "none";
        detail.classList.add("active");
        renderTeamPage(sport, teamName);
        window.scrollTo({{ top: 0, behavior: "instant" }});
      }} else if (hash.startsWith("#contenders/")) {{
        const sport = hash.slice(12).split("/")[0] || "cfb";
        mainDash.style.display = "none";
        detail.classList.add("active");
        renderContendersPage(sport, false);
        window.scrollTo({{ top: 0, behavior: "instant" }});
      }} else {{
        detail.classList.remove("active");
        detail.innerHTML = "";
        mainDash.style.display = "block";
      }}
    }}
    window.addEventListener("hashchange", handleRoute);
    handleRoute();
  </script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Build College Football & Basketball Power, Resume & Title Rankings Dashboard")
    parser.add_argument("--demo", action="store_true", help="Build demo index.html without calling live APIs")
    parser.add_argument("--out", type=str, default="index.html", help="Output HTML file path")
    args = parser.parse_args()

    now_et = datetime.now(ZoneInfo("America/New_York"))
    updated_label = now_et.strftime("%b %d, %Y at %I:%M %p ET")

    if args.demo:
        cfb_df, cfb_conf, cfb_up, cfb_games, cbb_df, cbb_conf, cbb_up, cbb_games = make_demo_data()
    else:
        api_key = os.environ.get("CBBD_API_KEY") or os.environ.get("CFBD_API_KEY")
        if not api_key:
            raise ValueError("Set the CBBD_API_KEY environment variable (or GitHub Actions secret).")
        cfb_df, cfb_conf, cfb_up, cfb_games = fetch_cfb_rankings(api_key)
        cbb_df, cbb_conf, cbb_up, cbb_games = fetch_cbb_rankings(api_key)

    Path("data").mkdir(exist_ok=True)
    cfb_df.to_csv("data/cfb_rankings.csv", index=False)
    cbb_df.to_csv("data/cbb_rankings.csv", index=False)

    html = render_html(cfb_df, cfb_conf, cfb_up, cbb_df, cbb_conf, cbb_up, updated_label, cfb_games=cfb_games, cbb_games=cbb_games)
    Path(args.out).write_text(html, encoding="utf-8")
    print(f"Wrote {args.out} ({len(cfb_df)} CFB teams, {len(cbb_df)} CBB teams) — {updated_label}")


if __name__ == "__main__":
    main()
