from __future__ import annotations

import json
import os
import pickle
import re
import urllib.request
import warnings
import xml.etree.ElementTree as ET
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import InconsistentVersionWarning

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="IPL Match Winner & Ball-by-Ball Predictor",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Franchise metadata (10 active IPL franchises; historical renames unified)
# ---------------------------------------------------------------------------
TEAM_META: dict[str, dict[str, str]] = {
    "Chennai Super Kings": {"short": "CSK", "color": "#FACC15", "bg": "rgba(250, 204, 21, 0.14)"},
    "Mumbai Indians": {"short": "MI", "color": "#38BDF8", "bg": "rgba(56, 189, 248, 0.14)"},
    "Royal Challengers Bengaluru": {"short": "RCB", "color": "#F87171", "bg": "rgba(248, 113, 113, 0.14)"},
    "Kolkata Knight Riders": {"short": "KKR", "color": "#C084FC", "bg": "rgba(192, 132, 252, 0.14)"},
    "Sunrisers Hyderabad": {"short": "SRH", "color": "#FB923C", "bg": "rgba(251, 146, 60, 0.14)"},
    "Rajasthan Royals": {"short": "RR", "color": "#F472B6", "bg": "rgba(244, 114, 182, 0.14)"},
    "Delhi Capitals": {"short": "DC", "color": "#60A5FA", "bg": "rgba(96, 165, 250, 0.14)"},
    "Punjab Kings": {"short": "PBKS", "color": "#EF4444", "bg": "rgba(239, 68, 68, 0.14)"},
    "Gujarat Titans": {"short": "GT", "color": "#2DD4BF", "bg": "rgba(45, 212, 191, 0.14)"},
    "Lucknow Super Giants": {"short": "LSG", "color": "#34D399", "bg": "rgba(52, 211, 153, 0.14)"},
}

TEAMS = list(TEAM_META.keys())

PRESETS = [
    {"label": "⚡ Powerplay (68/0 @ 6.0)", "score": 68, "wickets": 0, "overs": 6, "balls": 0, "help": "Explosive Powerplay start"},
    {"label": "⚖️ Middle Overs (108/3 @ 12.0)", "score": 108, "wickets": 3, "overs": 12, "balls": 0, "help": "Balanced mid-innings platform"},
    {"label": "🔥 Death Surge (156/4 @ 16.2)", "score": 156, "wickets": 4, "overs": 16, "balls": 2, "help": "Strong finish setup in death overs"},
    {"label": "🎯 Last Over (184/6 @ 19.0)", "score": 184, "wickets": 6, "overs": 19, "balls": 0, "help": "Nail-biting final over finish"},
]

INNINGS_MODES = ["Chasing a Target (2nd Innings)", "Batting First (1st Innings)"]


def format_team_name(team_name: str) -> str:
    meta = TEAM_META.get(team_name)
    if meta:
        return f"{meta['short']} — {team_name}"
    return team_name


def get_phase_label(overs_completed: float) -> str:
    if overs_completed <= 6.0:
        return "Powerplay (Overs 1–6)"
    if overs_completed <= 15.0:
        return "Middle Overs (Overs 7–15)"
    return "Death Overs (Overs 16–20)"


# ---------------------------------------------------------------------------
# Cached dataset, team, player & ball-by-ball preparation
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_base_data() -> dict[str, Any] | None:
    """Load and enrich IPL 2008-2025 matches and ball-by-ball deliveries once and cache."""
    matches_path = "matches.csv"
    deliveries_path = "deliveries.csv"
    if not (os.path.exists(matches_path) and os.path.exists(deliveries_path)):
        return None

    matches = pd.read_csv(
        matches_path,
        usecols=["id", "season", "date", "team1", "team2", "winner", "win_by_runs", "win_by_wickets", "player_of_match", "venue", "city"],
        dtype={"id": "int32", "season": "int16"},
    )
    decided = matches.dropna(subset=["winner"]).copy()

    deliveries = pd.read_csv(
        deliveries_path,
        usecols=[
            "match_id", "inning", "batting_team", "bowling_team",
            "over", "ball", "batsman", "bowler",
            "wide_runs", "noball_runs", "batsman_runs", "total_runs",
            "player_dismissed", "dismissal_kind",
        ],
        dtype={
            "match_id": "int32",
            "inning": "int8",
            "over": "int8",
            "ball": "int8",
            "wide_runs": "int8",
            "noball_runs": "int8",
            "batsman_runs": "int8",
            "total_runs": "int8",
        },
    )
    deliveries = deliveries[deliveries["inning"].isin([1, 2])].copy()
    deliveries = deliveries.merge(decided[["id", "season", "winner"]], left_on="match_id", right_on="id", how="inner")

    inn1_tot = deliveries[deliveries["inning"] == 1].groupby("match_id")["total_runs"].sum()

    deliveries["is_wicket"] = deliveries["player_dismissed"].notna().astype("int8")
    deliveries["current_score"] = deliveries.groupby(["match_id", "inning"])["total_runs"].cumsum().astype("int16")
    deliveries["wickets_lost"] = deliveries.groupby(["match_id", "inning"])["is_wicket"].cumsum().astype("int8")
    deliveries["balls_bowled"] = ((deliveries["over"] - 1) * 6 + deliveries["ball"].clip(upper=6)).clip(lower=1, upper=120).astype("int16")
    deliveries["balls_left"] = (120 - deliveries["balls_bowled"]).clip(lower=0).astype("int16")
    deliveries["crr"] = (deliveries["current_score"] * 6.0 / deliveries["balls_bowled"]).astype("float32")
    deliveries["won"] = (deliveries["batting_team"] == deliveries["winner"]).astype("int8")
    deliveries["target"] = np.where(
        deliveries["inning"] == 2,
        deliveries["match_id"].map(inn1_tot).fillna(160) + 1,
        np.nan,
    ).astype("float32")

    # Phase-by-phase team stats
    deliveries["phase"] = np.where(
        deliveries["over"] <= 6,
        "Powerplay (1–6)",
        np.where(deliveries["over"] <= 15, "Middle (7–15)", "Death (16–20)"),
    )
    deliveries["legal_ball"] = ((deliveries["wide_runs"] == 0) & (deliveries["noball_runs"] == 0)).astype("int8")

    # Batting & bowling phase stats per team
    bat_phase = (
        deliveries.groupby(["batting_team", "phase"], as_index=False)
        .agg(runs=("total_runs", "sum"), balls=("legal_ball", "sum"), wkts=("is_wicket", "sum"))
        .rename(columns={"batting_team": "team"})
    )
    bat_phase["bat_rr"] = bat_phase["runs"] * 6.0 / bat_phase["balls"].clip(lower=1)

    bowl_phase = (
        deliveries.groupby(["bowling_team", "phase"], as_index=False)
        .agg(runs_conceded=("total_runs", "sum"), balls=("legal_ball", "sum"), wkts_taken=("is_wicket", "sum"))
        .rename(columns={"bowling_team": "team"})
    )
    bowl_phase["bowl_econ"] = bowl_phase["runs_conceded"] * 6.0 / bowl_phase["balls"].clip(lower=1)
    team_phase = bat_phase.merge(bowl_phase, on=["team", "phase"], how="outer")

    # Season-by-season win rate per team
    t1_matches = decided[["season", "team1", "winner"]].rename(columns={"team1": "team"})
    t2_matches = decided[["season", "team2", "winner"]].rename(columns={"team2": "team"})
    all_team_matches = pd.concat([t1_matches, t2_matches], ignore_index=True)
    all_team_matches["won"] = (all_team_matches["team"] == all_team_matches["winner"]).astype("int8")
    season_win = (
        all_team_matches.groupby(["team", "season"], as_index=False)
        .agg(matches=("won", "count"), wins=("won", "sum"))
    )
    season_win["win_pct"] = season_win["wins"] * 100.0 / season_win["matches"]

    # Overall team batting/bowling win stats
    inn_end = deliveries.groupby(["match_id", "inning", "batting_team", "bowling_team"], as_index=False).agg(
        total=("total_runs", "sum"), won=("won", "first")
    )
    bat_overall = inn_end.groupby("batting_team", as_index=False).agg(
        bat_innings=("total", "count"), avg_score=("total", "mean"), bat_win_rate=("won", "mean")
    ).rename(columns={"batting_team": "team"})
    bowl_overall = inn_end.groupby("bowling_team", as_index=False).agg(
        bowl_innings=("total", "count"), avg_conceded=("total", "mean"), bowl_win_rate=("won", lambda s: 1.0 - float(s.mean()))
    ).rename(columns={"bowling_team": "team"})
    team_overall = bat_overall.merge(bowl_overall, on="team", how="outer")

    return {
        "matches": matches,
        "decided": decided,
        "deliveries": deliveries,
        "inn1_tot": inn1_tot,
        "team_phase": team_phase,
        "season_win": season_win,
        "team_overall": team_overall,
        "total_matches": int(len(matches)),
        "total_deliveries": int(len(deliveries)),
        "min_season": int(matches["season"].min()),
        "max_season": int(matches["season"].max()),
    }


@st.cache_data(show_spinner=False)
def compute_player_tables(era: str, team_filter: str) -> dict[str, pd.DataFrame]:
    """Compute batting, bowling, and phase breakdown tables filtered by era & optional team."""
    base = load_base_data()
    if base is None:
        return {"batters": pd.DataFrame(), "bowlers": pd.DataFrame(), "bat_phase": pd.DataFrame(), "bowl_phase": pd.DataFrame()}

    d = base["deliveries"]
    if era == "Recent Era (2022–2025)":
        d = d[d["season"] >= 2022]

    d_bat = d if team_filter == "All Teams" else d[d["batting_team"] == team_filter]
    d_bowl = d if team_filter == "All Teams" else d[d["bowling_team"] == team_filter]

    # Batting flags
    batter_ball = (d_bat["wide_runs"] == 0).astype("int8")
    is_four = (d_bat["batsman_runs"] == 4).astype("int8")
    is_six = (d_bat["batsman_runs"] == 6).astype("int8")
    is_dot_bat = ((d_bat["batsman_runs"] == 0) & (d_bat["wide_runs"] == 0)).astype("int8")

    bat_tmp = d_bat[["match_id", "batsman", "batsman_runs", "player_dismissed", "phase"]].copy()
    bat_tmp["batter_ball"] = batter_ball
    bat_tmp["is_four"] = is_four
    bat_tmp["is_six"] = is_six
    bat_tmp["is_dot"] = is_dot_bat
    bat_tmp["is_out"] = bat_tmp["player_dismissed"].notna().astype("int8")

    batters = (
        bat_tmp.groupby("batsman", as_index=False)
        .agg(
            innings=("match_id", "nunique"),
            runs=("batsman_runs", "sum"),
            balls=("batter_ball", "sum"),
            outs=("is_out", "sum"),
            fours=("is_four", "sum"),
            sixes=("is_six", "sum"),
            dots=("is_dot", "sum"),
        )
    )
    batters["avg"] = np.where(batters["outs"] > 0, np.divide(batters["runs"], batters["outs"], out=np.zeros(len(batters), dtype=float), where=batters["outs"] > 0), batters["runs"].astype(float))
    batters["sr"] = np.divide(batters["runs"] * 100.0, batters["balls"], out=np.zeros(len(batters), dtype=float), where=batters["balls"] > 0)
    batters["boundary_pct"] = np.divide((batters["fours"] + batters["sixes"]) * 100.0, batters["balls"], out=np.zeros(len(batters), dtype=float), where=batters["balls"] > 0)
    batters["dot_pct"] = np.divide(batters["dots"] * 100.0, batters["balls"], out=np.zeros(len(batters), dtype=float), where=batters["balls"] > 0)
    batters = batters.sort_values("runs", ascending=False).reset_index(drop=True)

    bat_phase = (
        bat_tmp.groupby(["batsman", "phase"], as_index=False)
        .agg(runs=("batsman_runs", "sum"), balls=("batter_ball", "sum"), fours=("is_four", "sum"), sixes=("is_six", "sum"))
    )
    bat_phase["sr"] = np.divide(bat_phase["runs"] * 100.0, bat_phase["balls"], out=np.zeros(len(bat_phase), dtype=float), where=bat_phase["balls"] > 0)

    # Bowling flags
    bowler_wkt = (
        d_bowl["player_dismissed"].notna()
        & ~d_bowl["dismissal_kind"].isin(["run out", "retired hurt", "obstructing the field", "retired out"])
    ).astype("int8")
    is_dot_bowl = (d_bowl["total_runs"] == 0).astype("int8")

    bowl_tmp = d_bowl[["match_id", "bowler", "total_runs", "legal_ball", "phase"]].copy()
    bowl_tmp["bowler_wkt"] = bowler_wkt
    bowl_tmp["is_dot"] = is_dot_bowl

    bowlers = (
        bowl_tmp.groupby("bowler", as_index=False)
        .agg(
            innings=("match_id", "nunique"),
            runs_conceded=("total_runs", "sum"),
            balls=("legal_ball", "sum"),
            wickets=("bowler_wkt", "sum"),
            dots=("is_dot", "sum"),
        )
    )
    bowlers["overs"] = (bowlers["balls"] // 6).astype(str) + "." + (bowlers["balls"] % 6).astype(str)
    bowlers["econ"] = np.divide(bowlers["runs_conceded"] * 6.0, bowlers["balls"], out=np.zeros(len(bowlers), dtype=float), where=bowlers["balls"] > 0)
    bowlers["avg"] = np.divide(bowlers["runs_conceded"], bowlers["wickets"], out=np.full(len(bowlers), np.nan, dtype=float), where=bowlers["wickets"] > 0)
    bowlers["sr"] = np.divide(bowlers["balls"], bowlers["wickets"], out=np.full(len(bowlers), np.nan, dtype=float), where=bowlers["wickets"] > 0)
    bowlers["dot_pct"] = np.divide(bowlers["dots"] * 100.0, bowlers["balls"], out=np.zeros(len(bowlers), dtype=float), where=bowlers["balls"] > 0)
    bowlers = bowlers.sort_values("wickets", ascending=False).reset_index(drop=True)

    bowl_phase = (
        bowl_tmp.groupby(["bowler", "phase"], as_index=False)
        .agg(runs_conceded=("total_runs", "sum"), balls=("legal_ball", "sum"), wickets=("bowler_wkt", "sum"))
    )
    bowl_phase["econ"] = np.divide(bowl_phase["runs_conceded"] * 6.0, bowl_phase["balls"], out=np.zeros(len(bowl_phase), dtype=float), where=bowl_phase["balls"] > 0)

    return {"batters": batters, "bowlers": bowlers, "bat_phase": bat_phase, "bowl_phase": bowl_phase}


def _extract_grouped_importance(
    model: RandomForestClassifier, feature_cols: list[str], label_map: dict[str, str]
) -> pd.DataFrame:
    raw_imp = pd.DataFrame({"feature": feature_cols, "weight": model.feature_importances_})
    bat_mask = raw_imp["feature"].str.startswith("batting_team_")
    bowl_mask = raw_imp["feature"].str.startswith("bowling_team_")
    bat_weight = float(raw_imp.loc[bat_mask, "weight"].sum())
    bowl_weight = float(raw_imp.loc[bowl_mask, "weight"].sum())

    core_imp = raw_imp.loc[~(bat_mask | bowl_mask)].copy()
    core_imp["label"] = core_imp["feature"].map(label_map)
    grouped = pd.concat(
        [
            core_imp[["label", "weight"]],
            pd.DataFrame(
                [
                    {"label": "Batting Team Strength", "weight": bat_weight},
                    {"label": "Bowling Team Strength", "weight": bowl_weight},
                ]
            ),
        ],
        ignore_index=True,
    )
    grouped["importance"] = grouped["weight"] / grouped["weight"].sum()
    return grouped[["label", "importance"]].sort_values("importance", ascending=True)


@st.cache_resource(show_spinner=False)
def load_all_overs_models() -> dict[str, Any]:
    """
    Train & cache tuned all-overs ball-by-ball Random Forest models (overs 0.1–20.0):
      - 'chase': 2nd-innings tuned RF (max_depth=10, min_samples_leaf=30 -> 79.95% acc / 0.8771 AUC on 2023-25)
      - 'first': 1st-innings tuned RF (max_depth=8, min_samples_leaf=50 -> 63.81% acc / 0.7058 AUC on 2023-25)
    """
    base = load_base_data()
    if base is not None:
        d = base["deliveries"]

        # 2nd-Innings Ball-by-Ball Chase Model
        c = d[d["inning"] == 2].iloc[::2].copy()
        c["runs_left"] = (c["target"] - c["current_score"]).clip(lower=0)
        c["rrr"] = np.where(c["balls_left"] > 0, c["runs_left"] * 6.0 / c["balls_left"], c["runs_left"] * 6.0)
        c["rr_diff"] = c["crr"] - c["rrr"]
        c["wickets_left"] = (10 - c["wickets_lost"]).clip(lower=0)
        c["resources_factor"] = c["balls_left"] * (c["wickets_left"] / 10.0)
        c["pressure"] = c["runs_left"] / np.maximum(c["wickets_left"], 1)

        chase_num = [
            "current_score", "wickets_lost", "balls_bowled", "balls_left", "crr",
            "target", "runs_left", "rrr", "rr_diff", "wickets_left", "resources_factor", "pressure",
        ]
        X_chase = pd.concat(
            [c[chase_num].astype(np.float32), pd.get_dummies(c[["batting_team", "bowling_team"]], dtype=np.float32)],
            axis=1,
        )
        chase_model = RandomForestClassifier(
            n_estimators=150, max_depth=10, min_samples_leaf=30, n_jobs=-1, random_state=42
        )
        chase_model.fit(X_chase, c["won"].values)
        chase_cols = list(X_chase.columns)
        chase_imp = _extract_grouped_importance(
            chase_model,
            chase_cols,
            {
                "runs_left": "Runs Needed",
                "rrr": "Required Run Rate",
                "rr_diff": "Run Rate Edge (CRR - RRR)",
                "target": "Target Score",
                "resources_factor": "Balls × Wickets Resources",
                "pressure": "Runs per Wicket Remaining",
                "balls_left": "Balls Remaining",
                "balls_bowled": "Balls Bowled",
                "crr": "Current Run Rate",
                "current_score": "Current Score",
                "wickets_lost": "Wickets Lost",
                "wickets_left": "Wickets in Hand",
            },
        )

        # 1st-Innings Ball-by-Ball Model
        f1 = d[d["inning"] == 1].iloc[::2].copy()
        f1["wickets_left"] = (10 - f1["wickets_lost"]).clip(lower=0)
        f1["projected_score"] = f1["crr"] * 20.0
        f1["pressure"] = f1["current_score"] / (f1["wickets_lost"] + 1.0)
        f1_num = [
            "current_score", "wickets_lost", "balls_bowled", "balls_left", "crr",
            "projected_score", "pressure", "wickets_left",
        ]
        X_first = pd.concat(
            [f1[f1_num].astype(np.float32), pd.get_dummies(f1[["batting_team", "bowling_team"]], dtype=np.float32)],
            axis=1,
        )
        first_model = RandomForestClassifier(
            n_estimators=150, max_depth=8, min_samples_leaf=50, n_jobs=-1, random_state=42
        )
        first_model.fit(X_first, f1["won"].values)
        first_cols = list(X_first.columns)
        first_imp = _extract_grouped_importance(
            first_model,
            first_cols,
            {
                "projected_score": "Projected 20-Over Total",
                "crr": "Current Run Rate",
                "current_score": "Current Score",
                "pressure": "Batting Cushion (Runs / (Wkts+1))",
                "balls_bowled": "Balls Bowled",
                "balls_left": "Balls Remaining",
                "wickets_lost": "Wickets Lost",
                "wickets_left": "Wickets in Hand",
            },
        )

        return {
            "uses_all_overs": True,
            "chase": {
                "model": chase_model,
                "cols": chase_cols,
                "col_index": {col: idx for idx, col in enumerate(chase_cols)},
                "imp": chase_imp,
            },
            "first": {
                "model": first_model,
                "cols": first_cols,
                "col_index": {col: idx for idx, col in enumerate(first_cols)},
                "imp": first_imp,
            },
        }

    # Fallback if CSVs missing
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InconsistentVersionWarning)
        with open("ipl_model.pkl", "rb") as f:
            fb = pickle.load(f)
    cols = list(fb.feature_names_in_)
    bundle = {
        "model": fb,
        "cols": cols,
        "col_index": {c: i for i, c in enumerate(cols)},
        "imp": pd.DataFrame([{"label": "Fallback Model", "importance": 1.0}]),
    }
    return {"uses_all_overs": False, "chase": bundle, "first": bundle}


def predict_ball_by_ball_batch(
    models_bundle: dict[str, Any],
    scores: np.ndarray,
    wickets: np.ndarray,
    balls_bowled: np.ndarray,
    batting_team: str,
    bowling_team: str,
    is_chasing: bool,
    target: np.ndarray | int | None = None,
) -> np.ndarray:
    """Vectorized win-probability inference across any over/ball (1..120) and match state."""
    key = "chase" if is_chasing else "first"
    spec = models_bundle[key]
    model = spec["model"]
    feature_cols = spec["cols"]
    col_index = spec["col_index"]

    n = len(scores)
    X = np.zeros((n, len(feature_cols)), dtype=np.float32)

    scores_f = np.asarray(scores, dtype=np.float64)
    wickets_f = np.clip(np.asarray(wickets, dtype=np.float64), 0.0, 10.0)
    balls_f = np.clip(np.asarray(balls_bowled, dtype=np.float64), 1.0, 120.0)
    balls_left_f = np.maximum(120.0 - balls_f, 0.0)
    crr_f = scores_f * 6.0 / balls_f
    wkts_left_f = np.maximum(10.0 - wickets_f, 0.0)

    def _set(col: str, vals: np.ndarray | float) -> None:
        if col in col_index:
            X[:, col_index[col]] = vals

    _set("current_score", scores_f)
    _set("wickets_lost", wickets_f)
    _set("balls_bowled", balls_f)
    _set("balls_left", balls_left_f)
    _set("crr", crr_f)
    _set("run_rate", crr_f)
    _set("wickets_left", wkts_left_f)

    if is_chasing and target is not None:
        target_f = np.asarray(target, dtype=np.float64)
        runs_left_f = np.maximum(target_f - scores_f, 0.0)
        rrr_f = np.divide(
            runs_left_f * 6.0,
            balls_left_f,
            out=runs_left_f * 6.0,
            where=balls_left_f > 0,
        )
        _set("target", target_f)
        _set("runs_left", runs_left_f)
        _set("rrr", rrr_f)
        _set("rr_diff", crr_f - rrr_f)
        _set("resources_factor", balls_left_f * (wkts_left_f / 10.0))
        _set("pressure", runs_left_f / np.maximum(wkts_left_f, 1.0))
    else:
        _set("projected_score", crr_f * 20.0)
        _set("pressure", scores_f / (wickets_f + 1.0))

    bat_col = f"batting_team_{batting_team}"
    if bat_col in col_index:
        X[:, col_index[bat_col]] = 1.0
    bowl_col = f"bowling_team_{bowling_team}"
    if bowl_col in col_index:
        X[:, col_index[bowl_col]] = 1.0

    probs = model.predict_proba(pd.DataFrame(X, columns=feature_cols))[:, 1]

    if is_chasing and target is not None:
        target_f = np.asarray(target, dtype=np.float64)
        probs = np.where(scores_f >= target_f, 1.0, probs)
        probs = np.where((balls_left_f <= 0) & (scores_f < target_f), 0.0, probs)
        probs = np.where((wickets_f >= 10) & (scores_f < target_f), 0.0, probs)
    else:
        probs = np.where(wickets_f >= 10, np.minimum(probs, 0.45), probs)

    return probs


def get_head_to_head(base: dict[str, Any] | None, bat_team: str, bowl_team: str) -> tuple[int, int, int]:
    if base is None:
        return 0, 0, 0
    m = base["decided"]
    mask = ((m["team1"] == bat_team) & (m["team2"] == bowl_team)) | (
        (m["team1"] == bowl_team) & (m["team2"] == bat_team)
    )
    h2h = m.loc[mask]
    return int(len(h2h)), int((h2h["winner"] == bat_team).sum()), int((h2h["winner"] == bowl_team).sum())


# ---------------------------------------------------------------------------
# Live IPL Integration (ESPNcricinfo RSS + Cricsheet Status)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=60, show_spinner=False)
def fetch_live_cricket_rss() -> dict[str, Any]:
    """Fetch live cricket scoreboard titles from ESPNcricinfo RSS (cached 60s)."""
    url = "https://static.cricinfo.com/rss/livescores.xml"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            xml_bytes = resp.read()
        root = ET.fromstring(xml_bytes)
        items = []
        for it in root.findall(".//item"):
            title = (it.findtext("title") or "").strip()
            link = (it.findtext("link") or "").strip()
            desc = (it.findtext("description") or "").strip()
            is_ipl = any(
                t in title or TEAM_META[t]["short"] in re.findall(r"\b[A-Z]{2,4}\b", title)
                for t in TEAMS
            )
            items.append({"title": title, "desc": desc, "link": link, "is_ipl": is_ipl})
        return {"ok": True, "items": items, "error": None}
    except Exception as exc:
        return {"ok": False, "items": [], "error": str(exc)}


@st.cache_data(ttl=300, show_spinner=False)
def check_cricsheet_remote() -> dict[str, Any]:
    """Check Cricsheet official IPL archive availability & size."""
    url = "https://cricsheet.org/downloads/ipl_json.zip"
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            size_mb = int(resp.headers.get("Content-Length", "0")) / (1024 * 1024)
            last_mod = resp.headers.get("Last-Modified", "Unknown")
            return {"ok": True, "size_mb": round(size_mb, 2), "last_modified": last_mod}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def parse_live_score_snippet(title: str) -> dict[str, Any] | None:
    """Attempt to extract team names & score/wickets from an RSS live score title."""
    found_teams = [t for t in TEAMS if t in title]
    if len(found_teams) < 2:
        return None
    parts = re.split(r"\s+v\s+", title, maxsplit=1)
    if len(parts) != 2:
        return None
    active_part = parts[0] if "*" in parts[0] else parts[1]
    other_part = parts[1] if active_part == parts[0] else parts[0]

    bat_match = next((t for t in TEAMS if t in active_part), found_teams[0])
    bowl_match = next((t for t in TEAMS if t in other_part and t != bat_match), found_teams[1])

    m_score = re.findall(r"(\d+)/(\d+)", active_part)
    score_val, wkts_val = (int(m_score[-1][0]), min(int(m_score[-1][1]), 10)) if m_score else (48, 1)

    m_opp = re.findall(r"(\d+)/(\d+)", other_part)
    is_chase = "*" in active_part and len(m_opp) > 0 and "*" not in other_part
    target_val = int(m_opp[-1][0]) + 1 if is_chase else 170
    return {
        "bat_team": bat_match,
        "bowl_team": bowl_match,
        "score": score_val,
        "wickets": wkts_val,
        "is_chasing": is_chase,
        "target": target_val,
    }


@st.cache_data(show_spinner=False)
def load_eval_report() -> dict[str, Any] | None:
    if os.path.exists("model_eval.json"):
        with open("model_eval.json", "r", encoding="utf-8") as f:
            return json.load(f)
    return None


# ---------------------------------------------------------------------------
# Session state initialization & callbacks
# ---------------------------------------------------------------------------
defaults = {
    "bat_team": "Chennai Super Kings",
    "bowl_team": "Mumbai Indians",
    "innings_mode": INNINGS_MODES[0],
    "target": 170,
    "target_slider": 170,
    "target_input": 170,
    "score": 48,
    "score_slider": 48,
    "score_input": 48,
    "wickets": 1,
    "overs_completed": 6,
    "balls_in_over": 0,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


def _sync_score_from_slider() -> None:
    st.session_state.score = int(st.session_state.score_slider)
    st.session_state.score_input = int(st.session_state.score_slider)


def _sync_score_from_input() -> None:
    val = int(st.session_state.score_input)
    st.session_state.score = val
    st.session_state.score_slider = min(val, 260)


def _sync_target_from_slider() -> None:
    st.session_state.target = int(st.session_state.target_slider)
    st.session_state.target_input = int(st.session_state.target_slider)


def _sync_target_from_input() -> None:
    val = int(st.session_state.target_input)
    st.session_state.target = val
    st.session_state.target_slider = min(max(val, 60), 280)


def _apply_preset(score_val: int, wickets_val: int, overs_val: int, balls_val: int) -> None:
    st.session_state.score = score_val
    st.session_state.score_slider = min(score_val, 260)
    st.session_state.score_input = score_val
    st.session_state.wickets = wickets_val
    st.session_state.overs_completed = overs_val
    st.session_state.balls_in_over = balls_val


def _swap_teams() -> None:
    st.session_state.bat_team, st.session_state.bowl_team = (
        st.session_state.bowl_team,
        st.session_state.bat_team,
    )


def _reset_defaults() -> None:
    for k, v in defaults.items():
        st.session_state[k] = v


if st.session_state.bowl_team == st.session_state.bat_team:
    st.session_state.bowl_team = next(t for t in TEAMS if t != st.session_state.bat_team)

# ---------------------------------------------------------------------------
# Load resources (cached)
# ---------------------------------------------------------------------------
models_bundle = load_all_overs_models()
base = load_base_data()
eval_report = load_eval_report()

bat_team = st.session_state.bat_team
bowl_team = st.session_state.bowl_team
bat_meta = TEAM_META[bat_team]
bowl_meta = TEAM_META[bowl_team]
bat_color = bat_meta["color"]
bowl_color = bowl_meta["color"]
bat_short = bat_meta["short"]
bowl_short = bowl_meta["short"]

# ---------------------------------------------------------------------------
# Sidebar: Quick Guide & Reset
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 📖 Quick Guide")
    st.markdown(
        """
        **Predict at ANY stage of the match (Overs 0.1–20.0):**
        1. Choose **Chasing (2nd Innings)** or **Batting First (1st Innings)**.
        2. Pick both **Batting Team** & **Bowling Team**.
        3. Enter **Runs**, **Wickets**, and **How Many Overs & Balls** have been bowled.
        4. Explore **Ball-by-Ball Replays**, **Player Stats**, **Team Analytics**, and **Live Scores**.
        """
    )
    st.divider()
    st.button("↺ Reset Matchup (CSK vs MI, 48/1 @ 6.0)", on_click=_reset_defaults, width="stretch")
    if base is not None:
        st.caption(
            f"All-Overs Tuned Random Forest trained on {base['total_deliveries']:,} deliveries "
            f"across {base['total_matches']:,} IPL matches ({base['min_season']}–{base['max_season']})."
        )

# ---------------------------------------------------------------------------
# Custom CSS Styling
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <style>
        .block-container {{
            padding-top: 1.15rem;
            padding-bottom: 2rem;
            max-width: 1380px;
        }}
        .hero-card {{
            background: linear-gradient(115deg, {bat_meta['bg']} 0%, rgba(17, 24, 39, 0.94) 50%, {bowl_meta['bg']} 100%);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-left: 4px solid {bat_color};
            border-right: 4px solid {bowl_color};
            border-radius: 14px;
            padding: 0.95rem 1.35rem;
            margin-bottom: 0.85rem;
        }}
        .hero-title {{
            font-size: 1.65rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #F8FAFC;
            margin: 0;
        }}
        .hero-sub {{
            font-size: 0.92rem;
            color: #CBD5E1;
            margin-top: 0.2rem;
        }}
        .pill-badge {{
            display: inline-block;
            padding: 3px 11px;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            background: rgba(15, 23, 42, 0.78);
            color: #F8FAFC;
            border: 1px solid rgba(148, 163, 184, 0.3);
            margin-bottom: 0.4rem;
        }}
        .kpi-card {{
            background: rgba(17, 24, 39, 0.88);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 12px;
            padding: 0.88rem 1.05rem;
            height: 100%;
        }}
        .kpi-label {{
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #94A3B8;
            font-weight: 600;
        }}
        .kpi-value {{
            font-size: 1.56rem;
            font-weight: 800;
            color: #F8FAFC;
            margin-top: 0.2rem;
            line-height: 1.15;
        }}
        .kpi-delta {{
            font-size: 0.8rem;
            margin-top: 0.28rem;
            font-weight: 600;
        }}
        .verdict-banner {{
            border-radius: 12px;
            padding: 0.85rem 1.15rem;
            margin: 0.7rem 0 0.8rem 0;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 8px;
        }}
        .ball-pill {{
            background: rgba(15, 23, 42, 0.78);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 10px;
            padding: 0.55rem 0.75rem;
            text-align: center;
        }}
        .stTabs [data-baseweb="tab-list"] {{
            gap: 6px;
            background-color: rgba(17, 24, 39, 0.65);
            padding: 6px;
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.14);
        }}
        .stTabs [data-baseweb="tab"] {{
            border-radius: 8px;
            padding: 8px 14px;
            font-weight: 600;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
is_chasing_preview = st.session_state.innings_mode == INNINGS_MODES[0]
ov_disp = int(st.session_state.overs_completed)
bl_disp = 0 if ov_disp >= 20 else int(st.session_state.balls_in_over)
over_str_preview = f"{ov_disp}.{bl_disp}"
target_pill = f" &bull; Target {int(st.session_state.target)}" if is_chasing_preview else " &bull; 1st Innings"

st.markdown(
    f"""
    <div class="hero-card">
        <span class="pill-badge">
            🏏 <span style="color:{bat_color};">{bat_short} (Batting)</span>
            &nbsp;vs&nbsp;
            <span style="color:{bowl_color};">{bowl_short} (Bowling)</span>
            &nbsp;&bull;&nbsp; Over {over_str_preview} &bull; {int(st.session_state.score)}/{int(st.session_state.wickets)}{target_pill}
        </span>
        <h1 class="hero-title">IPL Match Winner &amp; Ball-by-Ball Predictor</h1>
        <div class="hero-sub">
            Predict match outcomes at any over &amp; ball (0.1–20.0), analyze player &amp; team stats, replay ball-by-ball thrillers, and connect live feeds.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Main-Page Interactive Matchup, Overs & Target Controls
# ---------------------------------------------------------------------------
with st.container(border=True):
    innings_mode = st.radio(
        "Match Situation",
        INNINGS_MODES,
        key="innings_mode",
        horizontal=True,
        help="Choose 'Chasing a Target' for 2nd innings or 'Batting First' for 1st innings.",
    )
    is_chasing = innings_mode == INNINGS_MODES[0]

    c_teams, c_score, c_overs = st.columns([4.0, 4.0, 4.0], gap="medium")

    with c_teams:
        selected_bat = st.selectbox(
            "1. Batting Team (Required)",
            TEAMS,
            key="bat_team",
            format_func=format_team_name,
        )
        bowl_options = [t for t in TEAMS if t != selected_bat]
        if st.session_state.bowl_team not in bowl_options:
            st.session_state.bowl_team = bowl_options[0]

        selected_bowl = st.selectbox(
            "2. Bowling Team (Required)",
            bowl_options,
            key="bowl_team",
            format_func=format_team_name,
        )
        st.button("⇄ Swap Batting & Bowling Teams", on_click=_swap_teams, width="stretch")

    with c_score:
        st.slider(
            f"3. {TEAM_META[selected_bat]['short']} Current Score (Runs)",
            min_value=0,
            max_value=260,
            key="score_slider",
            on_change=_sync_score_from_slider,
        )
        sc_c1, sc_c2 = st.columns(2)
        with sc_c1:
            st.number_input(
                "Exact Runs",
                min_value=0,
                max_value=320,
                step=1,
                key="score_input",
                on_change=_sync_score_from_input,
            )
        with sc_c2:
            st.number_input(
                "Wickets Lost",
                min_value=0,
                max_value=10,
                step=1,
                key="wickets",
            )
        wkts_left = 10 - int(st.session_state.wickets)
        st.caption(f"**{wkts_left} wicket{'s' if wkts_left != 1 else ''} in hand**")

    with c_overs:
        ov_c1, ov_c2 = st.columns([2.2, 1.5])
        with ov_c1:
            st.slider(
                "4. How Many Overs Completed",
                min_value=0,
                max_value=20,
                key="overs_completed",
                help="Select completed overs (0 to 20) — works across Powerplay, Middle, and Death overs.",
            )
        with ov_c2:
            is_twenty = int(st.session_state.overs_completed) >= 20
            st.selectbox(
                "Balls in Over",
                [0, 1, 2, 3, 4, 5],
                key="balls_in_over",
                disabled=is_twenty,
                help="Exact legal balls bowled in the current over (0–5).",
            )

        if is_chasing:
            tg_c1, tg_c2 = st.columns([2.2, 1.5])
            with tg_c1:
                st.slider(
                    "5. Target Score",
                    min_value=60,
                    max_value=280,
                    key="target_slider",
                    on_change=_sync_target_from_slider,
                )
            with tg_c2:
                st.number_input(
                    "Exact Target",
                    min_value=1,
                    max_value=350,
                    step=1,
                    key="target_input",
                    on_change=_sync_target_from_input,
                )
        else:
            st.info("**1st Innings Mode**: Predicting final win chances from current run rate, overs left, and wickets.")

# Refresh active variables after widgets
bat_team = selected_bat
bowl_team = selected_bowl
bat_meta = TEAM_META[bat_team]
bowl_meta = TEAM_META[bowl_team]
bat_color = bat_meta["color"]
bowl_color = bowl_meta["color"]
bat_short = bat_meta["short"]
bowl_short = bowl_meta["short"]

# Quick match-phase presets
st.caption("Try a scenario across any match phase:")
preset_cols = st.columns(len(PRESETS))
for idx, p in enumerate(PRESETS):
    with preset_cols[idx]:
        st.button(
            p["label"],
            key=f"preset_{idx}",
            help=p["help"],
            width="stretch",
            on_click=_apply_preset,
            args=(p["score"], p["wickets"], p["overs"], p["balls"]),
        )

score = int(st.session_state.score)
wickets = int(st.session_state.wickets)
overs_completed = int(st.session_state.overs_completed)
balls_in_over = 0 if overs_completed >= 20 else int(st.session_state.balls_in_over)
raw_balls_bowled = overs_completed * 6 + balls_in_over
balls_bowled = max(raw_balls_bowled, 1)
balls_left = max(120 - raw_balls_bowled, 0)
overs_decimal = balls_bowled / 6.0
phase_label = get_phase_label(overs_decimal)

target_val = int(st.session_state.target) if is_chasing else None
crr = score * 6.0 / balls_bowled
runs_left = max(target_val - score, 0) if target_val is not None else None
req_rr = (
    (runs_left * 6.0 / balls_left if balls_left > 0 else runs_left * 6.0)
    if runs_left is not None
    else None
)

# ---------------------------------------------------------------------------
# Core Prediction + Vectorized Next-Ball Outcome Simulation
# ---------------------------------------------------------------------------
next_ball_bowled = min(balls_bowled + 1, 120)
next_wkt = min(wickets + 1, 10)

batch_scores = np.array([score, score, score + 1, score + 4, score + 6, score])
batch_wkts = np.array([wickets, wickets, wickets, wickets, wickets, next_wkt])
batch_balls = np.array([balls_bowled, next_ball_bowled, next_ball_bowled, next_ball_bowled, next_ball_bowled, next_ball_bowled])

batch_probs = predict_ball_by_ball_batch(
    models_bundle,
    batch_scores,
    batch_wkts,
    batch_balls,
    bat_team,
    bowl_team,
    is_chasing=is_chasing,
    target=target_val,
)

bat_prob = float(batch_probs[0])
bowl_prob = 1.0 - bat_prob

if bat_prob >= 0.50:
    winner_team, winner_short, winner_color, winner_bg, winner_prob = (
        bat_team, bat_short, bat_color, bat_meta["bg"], bat_prob
    )
    winner_role = "Chasing Team" if is_chasing else "Batting Team"
else:
    winner_team, winner_short, winner_color, winner_bg, winner_prob = (
        bowl_team, bowl_short, bowl_color, bowl_meta["bg"], bowl_prob
    )
    winner_role = "Defending Team" if is_chasing else "Bowling Team"

margin_pts = abs(bat_prob - bowl_prob) * 100
edge_icon, edge_label = (
    ("🏆", "Strong Favorite")
    if winner_prob >= 0.65
    else (("📈", "Clear Edge") if winner_prob >= 0.55 else ("⚖️", "Close Contest"))
)

h2h_total, h2h_bat_wins, h2h_bowl_wins = get_head_to_head(base, bat_team, bowl_team)
h2h_summary = (
    f"IPL Head-to-Head ({h2h_total} matches): <b>{bat_short} {h2h_bat_wins}</b> – <b>{h2h_bowl_wins} {bowl_short}</b>"
    if h2h_total > 0
    else f"Head-to-Head (2008–2025)"
)

over_txt = f"{overs_completed}.{balls_in_over}"
situation_phrase = (
    f"chasing <strong>{target_val}</strong> at {score}/{wickets} (Over {over_txt})"
    if is_chasing
    else f"at {score}/{wickets} (Over {over_txt})"
)

st.markdown(
    f"""
    <div class="verdict-banner" style="background:{winner_bg}; border:1px solid {winner_color}66;">
        <div style="font-size:1.05rem; font-weight:700; color:#F8FAFC;">
            {edge_icon} Projected Winner: <span style="color:{winner_color};">{winner_team} ({winner_prob*100:.1f}%)</span>
            &mdash; <span style="font-size:0.9rem; color:#E2E8F0;">{edge_label} ({winner_role}) &bull; {bat_short} {situation_phrase}</span>
        </div>
        <div style="font-size:0.86rem; color:#CBD5E1;">{phase_label} &bull; {h2h_summary}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Next-Ball Ball-by-Ball Outcome Impact Strip
nb_labels = [
    ("• Dot Ball (0)", batch_probs[1], "#94A3B8"),
    ("1️⃣ Single (1)", batch_probs[2], "#38BDF8"),
    ("4️⃣ Four (4)", batch_probs[3], "#22C55E"),
    ("6️⃣ Six (6)", batch_probs[4], "#10B981"),
    ("🔴 Wicket (W)", batch_probs[5], "#EF4444"),
]
st.caption(f"Live Next-Ball Impact ({bat_short} win probability after the very next delivery):")
nb_cols = st.columns(5, gap="small")
for col_obj, (lbl, p_val, clr) in zip(nb_cols, nb_labels):
    delta = (float(p_val) - bat_prob) * 100
    with col_obj:
        st.markdown(
            f"""
            <div class="ball-pill">
                <div style="font-size:0.78rem;color:#94A3B8;font-weight:600;">{lbl}</div>
                <div style="font-size:1.18rem;font-weight:800;color:{clr};">{float(p_val)*100:.1f}%</div>
                <div style="font-size:0.75rem;color:#CBD5E1;">{delta:+.1f} pts</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Top KPI Strip
# ---------------------------------------------------------------------------
k1, k2, k3, k4 = st.columns(4)

with k1:
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top:3px solid {winner_color};">
            <div class="kpi-label">Predicted Winner</div>
            <div class="kpi-value" style="color:{winner_color};">{winner_short} &bull; {winner_prob*100:.1f}%</div>
            <div class="kpi-delta" style="color:#CBD5E1;">Leads by {margin_pts:.1f} pts ({winner_role})</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with k2:
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top:3px solid {bat_color};">
            <div class="kpi-label">{bat_short} (Batting) Win %</div>
            <div class="kpi-value" style="color:{bat_color};">{bat_prob*100:.1f}%</div>
            <div class="kpi-delta" style="color:#94A3B8;">{score}/{wickets} &bull; CRR {crr:.2f} RPO</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with k3:
    if is_chasing and runs_left is not None and req_rr is not None:
        rrr_clr = "#22C55E" if crr >= req_rr else "#F59E0B"
        st.markdown(
            f"""
            <div class="kpi-card" style="border-top:3px solid {bowl_color};">
                <div class="kpi-label">Chase Equation</div>
                <div class="kpi-value">{runs_left} <span style="font-size:0.95rem;color:#94A3B8;">off {balls_left}b</span></div>
                <div class="kpi-delta" style="color:{rrr_clr};">Target {target_val} &bull; Req {req_rr:.2f} RPO</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        proj_total = int(round(crr * 20))
        st.markdown(
            f"""
            <div class="kpi-card" style="border-top:3px solid {bowl_color};">
                <div class="kpi-label">{bowl_short} (Bowling) Win %</div>
                <div class="kpi-value" style="color:{bowl_color};">{bowl_prob*100:.1f}%</div>
                <div class="kpi-delta" style="color:#94A3B8;">{balls_left} balls left &bull; Proj {proj_total}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with k4:
    h2h_val = f"{bat_short} {h2h_bat_wins}–{h2h_bowl_wins} {bowl_short}" if h2h_total > 0 else "No Prior Match"
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Head-to-Head (2008–2025)</div>
            <div class="kpi-value" style="color:#38BDF8;">{h2h_val}</div>
            <div class="kpi-delta" style="color:#94A3B8;">Across {h2h_total} IPL meetings</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Primary Visual Row: Win Split + Gauge + Over-by-Over / Score Curve
# ---------------------------------------------------------------------------
col_left, col_right = st.columns([5, 7], gap="medium")

with col_left:
    split_fig = go.Figure()
    split_fig.add_trace(
        go.Bar(
            y=["Split"],
            x=[bat_prob * 100],
            orientation="h",
            marker_color=bat_color,
            text=[f"{bat_short} {bat_prob*100:.1f}%"],
            textposition="inside",
            insidetextanchor="middle",
            textfont=dict(color="#090E1A", weight="bold", size=13),
        )
    )
    split_fig.add_trace(
        go.Bar(
            y=["Split"],
            x=[bowl_prob * 100],
            orientation="h",
            marker_color=bowl_color,
            text=[f"{bowl_short} {bowl_prob*100:.1f}%"],
            textposition="inside",
            insidetextanchor="middle",
            textfont=dict(color="#090E1A", weight="bold", size=13),
        )
    )
    split_fig.update_layout(
        barmode="stack",
        title=dict(text=f"<b>Win Split: {bat_short} vs {bowl_short}</b>", font=dict(size=14, color="#E2E8F0")),
        height=105,
        margin=dict(l=12, r=12, t=42, b=8),
        paper_bgcolor="rgba(17, 24, 39, 0.75)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        xaxis=dict(range=[0, 100], visible=False),
        yaxis=dict(visible=False),
    )
    st.plotly_chart(split_fig, width="stretch", config={"displayModeBar": False})

    sub_caption = f"Over {over_txt} &bull; {score}/{wickets}" + (f" chasing {target_val}" if is_chasing else "")
    gauge_fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=winner_prob * 100,
            number={"suffix": "%", "font": {"size": 42, "color": "#F8FAFC"}},
            delta={"reference": 50, "increasing": {"color": winner_color}, "suffix": "%"},
            title={"text": f"<b>Projected Winner: {winner_short}</b><br><span style='font-size:12px;color:#94A3B8;'>{sub_caption}</span>", "font": {"size": 15, "color": "#E2E8F0"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#475569", "tickfont": {"color": "#94A3B8"}},
                "bar": {"color": winner_color, "thickness": 0.32},
                "bgcolor": "rgba(15, 23, 42, 0.7)",
                "borderwidth": 1,
                "bordercolor": "rgba(148, 163, 184, 0.2)",
                "steps": [
                    {"range": [0, 50], "color": "rgba(51, 65, 85, 0.35)"},
                    {"range": [50, 65], "color": "rgba(56, 189, 248, 0.16)"},
                    {"range": [65, 100], "color": "rgba(34, 197, 94, 0.18)"},
                ],
                "threshold": {"line": {"color": "#F8FAFC", "width": 2}, "thickness": 0.75, "value": 50},
            },
        )
    )
    gauge_fig.update_layout(height=275, margin=dict(l=22, r=22, t=58, b=8), paper_bgcolor="rgba(17, 24, 39, 0.75)")
    st.plotly_chart(gauge_fig, width="stretch", config={"displayModeBar": False})

with col_right:
    max_curve = max(int((target_val or 220) + 10), score + 30, 120)
    min_curve = max(0, score - 50)
    score_grid = np.linspace(min_curve, max_curve, 45).round().astype(int)
    score_grid = np.unique(np.append(score_grid, score))

    grid_probs = predict_ball_by_ball_batch(
        models_bundle,
        score_grid,
        np.full_like(score_grid, wickets),
        np.full_like(score_grid, balls_bowled),
        bat_team,
        bowl_team,
        is_chasing=is_chasing,
        target=target_val,
    )

    curve_fig = go.Figure()
    curve_fig.add_hline(y=50, line_dash="dot", line_color="rgba(148,163,184,0.45)", annotation_text="50% Even")
    curve_fig.add_trace(
        go.Scatter(
            x=score_grid,
            y=grid_probs * 100,
            mode="lines",
            name=f"{bat_short} Win %",
            line=dict(color=bat_color, width=3.5),
            hovertemplate=f"Score: %{{x}}/{wickets}<br>{bat_short} Win %: %{{y:.1f}}%<extra></extra>",
        )
    )
    curve_fig.add_trace(
        go.Scatter(
            x=score_grid,
            y=(1.0 - grid_probs) * 100,
            mode="lines",
            name=f"{bowl_short} Win %",
            line=dict(color=bowl_color, width=3.0, dash="dot"),
            hovertemplate=f"Score: %{{x}}/{wickets}<br>{bowl_short} Win %: %{{y:.1f}}%<extra></extra>",
        )
    )
    curve_fig.add_trace(
        go.Scatter(
            x=[score],
            y=[bat_prob * 100],
            mode="markers+text",
            text=[f"{bat_short}: {bat_prob*100:.1f}%"],
            textposition="top center",
            textfont=dict(color=bat_color, size=12),
            marker=dict(size=12, color=bat_color, line=dict(width=2, color="#FFFFFF"), symbol="diamond"),
            showlegend=False,
        )
    )
    curve_fig.add_trace(
        go.Scatter(
            x=[score],
            y=[bowl_prob * 100],
            mode="markers+text",
            text=[f"{bowl_short}: {bowl_prob*100:.1f}%"],
            textposition="bottom center",
            textfont=dict(color=bowl_color, size=12),
            marker=dict(size=11, color=bowl_color, line=dict(width=2, color="#FFFFFF"), symbol="circle"),
            showlegend=False,
        )
    )
    curve_fig.update_layout(
        title=dict(
            text=f"<b>{bat_short} vs {bowl_short}: Win Crossover at Over {over_txt} ({wickets} wkts)</b>",
            font=dict(size=15, color="#E2E8F0"),
        ),
        height=392,
        margin=dict(l=16, r=16, t=54, b=16),
        paper_bgcolor="rgba(17, 24, 39, 0.75)",
        plot_bgcolor="rgba(15, 23, 42, 0.45)",
        xaxis=dict(title=f"{bat_short} Runs at Over {over_txt}", gridcolor="rgba(148,163,184,0.12)"),
        yaxis=dict(title="Win Chance (%)", gridcolor="rgba(148,163,184,0.12)", range=[0, 100]),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)"),
        hovermode="x unified",
    )
    st.plotly_chart(curve_fig, width="stretch", config={"displayModeBar": False})

# ---------------------------------------------------------------------------
# Deep-Dive Feature Tabs
# ---------------------------------------------------------------------------
tab_bbb, tab_players, tab_teams, tab_live, tab_eval = st.tabs(
    [
        "⚾ Ball-by-Ball Predictor",
        "🌟 Player Performance",
        "📊 Detailed Team Stats",
        "📡 Live IPL Integration",
        "🧠 Model Evaluation & Tuning",
    ]
)

# === TAB 1: Ball-by-Ball Match Replay & Win Probability Worm ===
with tab_bbb:
    if base is None:
        st.info("Dataset files (`matches.csv`, `deliveries.csv`) not found.")
    else:
        st.caption("Replay any IPL match (2008–2025) ball-by-ball with live win probability swings across all 20 overs.")
        m_df = base["decided"].copy()
        bbb_c1, bbb_c2, bbb_c3 = st.columns([2, 3, 5], gap="medium")
        with bbb_c1:
            seasons_avail = sorted(m_df["season"].unique(), reverse=True)
            sel_season = st.selectbox("Season", seasons_avail, index=0, key="bbb_season")
        with bbb_c2:
            team_opts_bbb = ["All Teams"] + TEAMS
            sel_team_bbb = st.selectbox("Filter Team", team_opts_bbb, index=0, key="bbb_team")

        m_filt = m_df[m_df["season"] == sel_season].copy()
        if sel_team_bbb != "All Teams":
            m_filt = m_filt[(m_filt["team1"] == sel_team_bbb) | (m_filt["team2"] == sel_team_bbb)]
        m_filt = m_filt.sort_values("id", ascending=False)

        if m_filt.empty:
            st.warning("No matches found for that season/team filter.")
        else:
            match_labels = {
                int(r.id): f"{r.date}: {TEAM_META.get(r.team1, {}).get('short', r.team1)} vs {TEAM_META.get(r.team2, {}).get('short', r.team2)} (Winner: {TEAM_META.get(r.winner, {}).get('short', r.winner)})"
                for r in m_filt.itertuples()
            }
            with bbb_c3:
                sel_match_id = st.selectbox(
                    "Select Match",
                    list(match_labels.keys()),
                    format_func=lambda mid: match_labels[mid],
                    key="bbb_match_id",
                )

            match_deliv = base["deliveries"][base["deliveries"]["match_id"] == sel_match_id].copy()
            inn_choice = st.radio(
                "Innings to Replay",
                ["2nd Innings (Chase)", "1st Innings"],
                horizontal=True,
                key="bbb_inn_radio",
            )
            inn_num = 2 if inn_choice.startswith("2nd") else 1
            inn_d = match_deliv[match_deliv["inning"] == inn_num].reset_index(drop=True)

            if inn_d.empty:
                st.info("No ball-by-ball deliveries recorded for this innings.")
            else:
                inn_bat = str(inn_d["batting_team"].iloc[0])
                inn_bowl = str(inn_d["bowling_team"].iloc[0])
                inn_target = int(inn_d["target"].iloc[0]) if inn_num == 2 and pd.notna(inn_d["target"].iloc[0]) else None

                worm_probs = predict_ball_by_ball_batch(
                    models_bundle,
                    inn_d["current_score"].values,
                    inn_d["wickets_lost"].values,
                    inn_d["balls_bowled"].values,
                    inn_bat,
                    inn_bowl,
                    is_chasing=(inn_num == 2),
                    target=inn_target,
                )
                inn_d["bat_win_pct"] = worm_probs * 100.0
                inn_d["over_ball"] = (inn_d["over"] - 1).astype(str) + "." + inn_d["ball"].astype(str)

                max_b = len(inn_d)
                ball_cursor = st.slider(
                    "Scrub Match Timeline (Ball Number)",
                    min_value=1,
                    max_value=max_b,
                    value=max_b,
                    key="bbb_cursor",
                )
                sub_d = inn_d.iloc[:ball_cursor]
                cur_row = sub_d.iloc[-1]

                # Match state summary at scrubbed ball
                mc1, mc2, mc3, mc4 = st.columns(4)
                mc1.metric("Batting Team", f"{TEAM_META.get(inn_bat, {}).get('short', inn_bat)} ({cur_row['current_score']}/{cur_row['wickets_lost']})")
                mc2.metric("Over", f"{cur_row['over_ball']}")
                mc3.metric("Live Win Prob", f"{cur_row['bat_win_pct']:.1f}%")
                mc4.metric("Target" if inn_num == 2 else "Run Rate", f"{inn_target}" if inn_num == 2 else f"{cur_row['crr']:.2f} RPO")

                bat_clr_m = TEAM_META.get(inn_bat, {}).get("color", "#38BDF8")
                worm_fig = go.Figure()
                worm_fig.add_hline(y=50, line_dash="dot", line_color="rgba(148,163,184,0.45)")
                worm_fig.add_trace(
                    go.Scatter(
                        x=np.arange(1, len(sub_d) + 1),
                        y=sub_d["bat_win_pct"],
                        mode="lines",
                        name=f"{inn_bat} Win %",
                        line=dict(color=bat_clr_m, width=3),
                        customdata=np.stack([sub_d["over_ball"], sub_d["current_score"], sub_d["wickets_lost"], sub_d["batsman"], sub_d["bowler"]], axis=-1),
                        hovertemplate="Over %{customdata[0]}<br>Score: %{customdata[1]}/%{customdata[2]}<br>%{customdata[3]} vs %{customdata[4]}<br>Win %: %{y:.1f}%<extra></extra>",
                    )
                )
                wkt_pts = sub_d[sub_d["is_wicket"] == 1]
                if not wkt_pts.empty:
                    worm_fig.add_trace(
                        go.Scatter(
                            x=wkt_pts.index + 1,
                            y=wkt_pts["bat_win_pct"],
                            mode="markers",
                            name="Wicket",
                            marker=dict(size=9, color="#EF4444", symbol="x"),
                            hovertemplate="Wicket! Over " + wkt_pts["over_ball"] + "<extra></extra>",
                        )
                    )
                worm_fig.update_layout(
                    title=f"<b>Ball-by-Ball Win Probability Worm: {inn_bat} vs {inn_bowl}</b>",
                    height=350,
                    margin=dict(l=16, r=16, t=48, b=16),
                    paper_bgcolor="rgba(17, 24, 39, 0.75)",
                    plot_bgcolor="rgba(15, 23, 42, 0.45)",
                    xaxis=dict(title="Delivery Number", gridcolor="rgba(148,163,184,0.12)"),
                    yaxis=dict(title=f"{inn_bat} Win %", range=[0, 100], gridcolor="rgba(148,163,184,0.12)"),
                )
                st.plotly_chart(worm_fig, width="stretch", config={"displayModeBar": False})

# === TAB 2: Player-Level Performance Analysis ===
with tab_players:
    st.caption("Explore batting, bowling, phase splits (Powerplay / Middle / Death), and Batter-vs-Bowler matchups (2008–2025).")
    pf_c1, pf_c2 = st.columns(2, gap="medium")
    with pf_c1:
        era_choice = st.radio("Era Filter", ["All Seasons (2008–2025)", "Recent Era (2022–2025)"], horizontal=True, key="player_era")
    with pf_c2:
        team_filter_p = st.selectbox("Team Filter", ["All Teams"] + TEAMS, key="player_team_filter")

    ptables = compute_player_tables(era_choice, team_filter_p)
    batters_df = ptables["batters"]
    bowlers_df = ptables["bowlers"]

    p_sub1, p_sub2, p_sub3 = st.tabs(["🏏 Batting Leaders & Profile", "🎯 Bowling Leaders & Profile", "⚔️ Batter vs. Bowler"])

    with p_sub1:
        if batters_df.empty:
            st.info("No batting records for this filter.")
        else:
            b_left, b_right = st.columns([5.5, 4.5], gap="medium")
            with b_left:
                st.markdown("#### Top Run Scorers")
                top_bat = batters_df.head(15)[["batsman", "innings", "runs", "balls", "avg", "sr", "fours", "sixes", "boundary_pct"]].copy()
                top_bat.columns = ["Batter", "Inn", "Runs", "Balls", "Avg", "SR", "4s", "6s", "Bndry %"]
                st.dataframe(
                    top_bat.style.format({"Avg": "{:.1f}", "SR": "{:.1f}", "Bndry %": "{:.1f}"}),
                    width="stretch",
                    hide_index=True,
                    height=380,
                )
            with b_right:
                sel_batter = st.selectbox("Inspect Batter Phase Breakdown", batters_df["batsman"].head(120).tolist(), key="sel_batter")
                bp = ptables["bat_phase"]
                bp_player = bp[bp["batsman"] == sel_batter].copy()
                b_row = batters_df[batters_df["batsman"] == sel_batter].iloc[0]
                bm1, bm2, bm3 = st.columns(3)
                bm1.metric("Runs", f"{int(b_row['runs'])}")
                bm2.metric("Strike Rate", f"{b_row['sr']:.1f}")
                bm3.metric("Dot %", f"{b_row['dot_pct']:.1f}%")

                phase_order = ["Powerplay (1–6)", "Middle (7–15)", "Death (16–20)"]
                bp_player["phase"] = pd.Categorical(bp_player["phase"], categories=phase_order, ordered=True)
                bp_player = bp_player.sort_values("phase")
                bp_fig = go.Figure(
                    go.Bar(
                        x=bp_player["phase"].astype(str),
                        y=bp_player["sr"],
                        text=[f"SR {sr:.1f}<br>({r}r)" for sr, r in zip(bp_player["sr"], bp_player["runs"])],
                        textposition="outside",
                        marker_color=["#38BDF8", "#FACC15", "#22C55E"],
                    )
                )
                bp_fig.update_layout(
                    title=f"<b>{sel_batter}: Strike Rate by Phase</b>",
                    height=290,
                    margin=dict(l=12, r=12, t=44, b=12),
                    paper_bgcolor="rgba(17, 24, 39, 0.75)",
                    plot_bgcolor="rgba(15, 23, 42, 0.45)",
                    yaxis=dict(title="Strike Rate", range=[0, max(float(bp_player["sr"].max() if not bp_player.empty else 150) * 1.25, 160)]),
                )
                st.plotly_chart(bp_fig, width="stretch", config={"displayModeBar": False})

    with p_sub2:
        if bowlers_df.empty:
            st.info("No bowling records for this filter.")
        else:
            w_left, w_right = st.columns([5.5, 4.5], gap="medium")
            with w_left:
                st.markdown("#### Top Wicket Takers")
                top_bowl = bowlers_df.head(15)[["bowler", "innings", "overs", "runs_conceded", "wickets", "econ", "avg", "dot_pct"]].copy()
                top_bowl.columns = ["Bowler", "Inn", "Overs", "Runs", "Wkts", "Econ", "Avg", "Dot %"]
                st.dataframe(
                    top_bowl.style.format({"Econ": "{:.2f}", "Avg": "{:.1f}", "Dot %": "{:.1f}"}),
                    width="stretch",
                    hide_index=True,
                    height=380,
                )
            with w_right:
                sel_bowler = st.selectbox("Inspect Bowler Phase Breakdown", bowlers_df["bowler"].head(120).tolist(), key="sel_bowler")
                bw_p = ptables["bowl_phase"]
                bw_player = bw_p[bw_p["bowler"] == sel_bowler].copy()
                w_row = bowlers_df[bowlers_df["bowler"] == sel_bowler].iloc[0]
                wm1, wm2, wm3 = st.columns(3)
                wm1.metric("Wickets", f"{int(w_row['wickets'])}")
                wm2.metric("Economy", f"{w_row['econ']:.2f}")
                wm3.metric("Dot %", f"{w_row['dot_pct']:.1f}%")

                phase_order = ["Powerplay (1–6)", "Middle (7–15)", "Death (16–20)"]
                bw_player["phase"] = pd.Categorical(bw_player["phase"], categories=phase_order, ordered=True)
                bw_player = bw_player.sort_values("phase")
                bw_fig = go.Figure(
                    go.Bar(
                        x=bw_player["phase"].astype(str),
                        y=bw_player["econ"],
                        text=[f"Econ {e:.2f}<br>({int(w)}w)" for e, w in zip(bw_player["econ"], bw_player["wickets"])],
                        textposition="outside",
                        marker_color=["#38BDF8", "#A855F7", "#EF4444"],
                    )
                )
                bw_fig.update_layout(
                    title=f"<b>{sel_bowler}: Economy by Phase</b>",
                    height=290,
                    margin=dict(l=12, r=12, t=44, b=12),
                    paper_bgcolor="rgba(17, 24, 39, 0.75)",
                    plot_bgcolor="rgba(15, 23, 42, 0.45)",
                    yaxis=dict(title="Economy Rate", range=[0, max(float(bw_player["econ"].max() if not bw_player.empty else 10) * 1.28, 11)]),
                )
                st.plotly_chart(bw_fig, width="stretch", config={"displayModeBar": False})

    with p_sub3:
        if base is not None and not batters_df.empty and not bowlers_df.empty:
            h_c1, h_c2 = st.columns(2)
            with h_c1:
                h_bat = st.selectbox("Select Batter", batters_df["batsman"].head(150).tolist(), index=0, key="h2h_batter")
            with h_c2:
                h_bowl = st.selectbox("Select Bowler", bowlers_df["bowler"].head(150).tolist(), index=0, key="h2h_bowler")

            d_all = base["deliveries"]
            if era_choice == "Recent Era (2022–2025)":
                d_all = d_all[d_all["season"] >= 2022]
            duel = d_all[(d_all["batsman"] == h_bat) & (d_all["bowler"] == h_bowl)]
            if duel.empty:
                st.info(f"No balls bowled between **{h_bat}** and **{h_bowl}** in {era_choice}.")
            else:
                duel_balls = int((duel["wide_runs"] == 0).sum())
                duel_runs = int(duel["batsman_runs"].sum())
                duel_wkts = int((duel["player_dismissed"].notna() & ~duel["dismissal_kind"].isin(["run out", "retired hurt", "obstructing the field", "retired out"])).sum())
                duel_fours = int((duel["batsman_runs"] == 4).sum())
                duel_sixes = int((duel["batsman_runs"] == 6).sum())
                duel_sr = duel_runs * 100.0 / max(duel_balls, 1)

                dm1, dm2, dm3, dm4, dm5 = st.columns(5)
                dm1.metric("Balls Faced", duel_balls)
                dm2.metric("Runs Scored", duel_runs)
                dm3.metric("Dismissals", duel_wkts)
                dm4.metric("Batter SR", f"{duel_sr:.1f}")
                dm5.metric("4s / 6s", f"{duel_fours} / {duel_sixes}")

# === TAB 3: Detailed Team Statistics ===
with tab_teams:
    if base is None:
        st.info("Dataset files not found.")
    else:
        st.caption(f"Detailed phase-by-phase performance & seasonal win trends (2008–2025) for {bat_team} vs {bowl_team}.")
        tp = base["team_phase"]
        tp_bat = tp[tp["team"] == bat_team].copy()
        tp_bowl = tp[tp["team"] == bowl_team].copy()
        phase_order = ["Powerplay (1–6)", "Middle (7–15)", "Death (16–20)"]

        t_col1, t_col2 = st.columns(2, gap="medium")
        with t_col1:
            phase_fig = go.Figure()
            for tm, tm_df, clr, col_y, role in [
                (bat_short, tp_bat, bat_color, "bat_rr", "Batting RR"),
                (bowl_short, tp_bowl, bowl_color, "bowl_econ", "Bowling Econ"),
            ]:
                sub = tm_df.copy()
                sub["phase"] = pd.Categorical(sub["phase"], categories=phase_order, ordered=True)
                sub = sub.sort_values("phase")
                phase_fig.add_trace(
                    go.Bar(
                        name=f"{tm} ({role})",
                        x=sub["phase"].astype(str),
                        y=sub[col_y],
                        marker_color=clr,
                        text=[f"{v:.2f}" for v in sub[col_y]],
                        textposition="outside",
                    )
                )
            phase_fig.update_layout(
                barmode="group",
                title=f"<b>Phase Comparison: {bat_short} Batting RR vs {bowl_short} Economy</b>",
                height=350,
                margin=dict(l=16, r=16, t=48, b=16),
                paper_bgcolor="rgba(17, 24, 39, 0.75)",
                plot_bgcolor="rgba(15, 23, 42, 0.45)",
                yaxis=dict(title="Runs per Over", range=[0, 12.5], gridcolor="rgba(148,163,184,0.12)"),
                legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)"),
            )
            st.plotly_chart(phase_fig, width="stretch", config={"displayModeBar": False})

        with t_col2:
            sw = base["season_win"]
            sw_fig = go.Figure()
            for tm_full, tm_s, clr in [(bat_team, bat_short, bat_color), (bowl_team, bowl_short, bowl_color)]:
                sub = sw[sw["team"] == tm_full].sort_values("season")
                sw_fig.add_trace(
                    go.Scatter(
                        x=sub["season"],
                        y=sub["win_pct"],
                        mode="lines+markers",
                        name=tm_s,
                        line=dict(color=clr, width=2.8),
                    )
                )
            sw_fig.update_layout(
                title=f"<b>Season-by-Season Win Rate ({bat_short} vs {bowl_short})</b>",
                height=350,
                margin=dict(l=16, r=16, t=48, b=16),
                paper_bgcolor="rgba(17, 24, 39, 0.75)",
                plot_bgcolor="rgba(15, 23, 42, 0.45)",
                xaxis=dict(title="IPL Season", gridcolor="rgba(148,163,184,0.12)"),
                yaxis=dict(title="Win Rate (%)", range=[0, 100], gridcolor="rgba(148,163,184,0.12)"),
                legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)"),
            )
            st.plotly_chart(sw_fig, width="stretch", config={"displayModeBar": False})

        # Overall League Table for all 10 active IPL teams
        ov_df = base["team_overall"]
        ov_active = ov_df[ov_df["team"].isin(TEAMS)].copy()
        ov_active["bat_win_pct"] = ov_active["bat_win_rate"] * 100
        ov_active["bowl_win_pct"] = ov_active["bowl_win_rate"] * 100
        ov_show = ov_active[["team", "bat_innings", "avg_score", "bat_win_pct", "avg_conceded", "bowl_win_pct"]].sort_values("bat_win_pct", ascending=False)
        ov_show.columns = ["Franchise", "Bat Inn", "Avg Score", "Bat Win %", "Avg Conceded", "Bowl Win %"]
        st.markdown("#### Active IPL Franchises Summary (2008–2025)")
        st.dataframe(
            ov_show.style.format({"Avg Score": "{:.1f}", "Bat Win %": "{:.1f}%", "Avg Conceded": "{:.1f}", "Bowl Win %": "{:.1f}%"}),
            width="stretch",
            hide_index=True,
        )

# === TAB 4: Live IPL Match Data Integration ===
with tab_live:
    st.caption("Connects to live cricket score feeds (`ESPNcricinfo RSS`) and checks Cricsheet archive sync status.")
    l_col1, l_col2 = st.columns([6, 4], gap="medium")

    with l_col1:
        if st.button("🔄 Refresh Live Cricket Feed", key="refresh_rss"):
            fetch_live_cricket_rss.clear()
        rss = fetch_live_cricket_rss()
        if not rss["ok"]:
            st.warning(f"Live RSS feed temporarily unreachable: {rss['error']}")
        else:
            ipl_items = [x for x in rss["items"] if x["is_ipl"]]
            if ipl_items:
                st.success(f"Found {len(ipl_items)} live IPL match update(s) in feed!")
                for idx_l, item in enumerate(ipl_items):
                    st.markdown(f"**🏏 {item['title']}**")
                    parsed = parse_live_score_snippet(item["title"])
                    if parsed:
                        if st.button(f"Load into Predictor ({parsed['bat_team']} {parsed['score']}/{parsed['wickets']})", key=f"load_live_{idx_l}"):
                            st.session_state.bat_team = parsed["bat_team"]
                            st.session_state.bowl_team = parsed["bowl_team"]
                            st.session_state.innings_mode = INNINGS_MODES[0] if parsed["is_chasing"] else INNINGS_MODES[1]
                            st.session_state.target = parsed["target"]
                            st.session_state.target_slider = min(max(parsed["target"], 60), 280)
                            st.session_state.target_input = parsed["target"]
                            _apply_preset(parsed["score"], parsed["wickets"], 6, 0)
                            st.rerun()
            else:
                st.info("No live IPL match is currently active in the ESPNcricinfo live feed. Showing active live cricket matches:")
                for item in rss["items"][:8]:
                    st.markdown(f"- {item['title']}")

    with l_col2:
        st.markdown("#### Cricsheet Official Dataset Sync")
        if base is not None:
            st.success(
                f"Local archive active: **{base['min_season']}–{base['max_season']}** "
                f"({base['total_matches']:,} matches, {base['total_deliveries']:,} deliveries)"
            )
        if st.button("Check Cricsheet Remote Archive", key="check_cricsheet_btn"):
            cs_status = check_cricsheet_remote()
            if cs_status["ok"]:
                st.info(f"Remote `ipl_json.zip` online ({cs_status['size_mb']} MB, Last-Modified: {cs_status['last_modified']})")
            else:
                st.warning(f"Could not reach Cricsheet: {cs_status['error']}")

# === TAB 5: Model Evaluation & Tuning ===
with tab_eval:
    st.caption(
        "Models are evaluated on unseen IPL 2023–2025 matches (strict temporal split: trained on 2008–2022, tested on 2023–2025)."
    )
    if eval_report is not None:
        ev_c1, ev_c2 = st.columns(2, gap="medium")
        with ev_c1:
            st.markdown(f"#### 2nd-Innings Chase Model Benchmark ({eval_report['chase_test_balls']:,} unseen balls)")
            df_ce = pd.DataFrame(eval_report["chase_eval"])
            df_ce.columns = ["Model", "Accuracy", "ROC-AUC", "Log-Loss", "Brier Score"]
            st.dataframe(
                df_ce.style.format({"Accuracy": "{:.2%}", "ROC-AUC": "{:.4f}", "Log-Loss": "{:.4f}", "Brier Score": "{:.4f}"}),
                width="stretch",
                hide_index=True,
            )
        with ev_c2:
            st.markdown(f"#### 1st-Innings Model Benchmark ({eval_report['first_test_balls']:,} unseen balls)")
            df_fe = pd.DataFrame(eval_report["first_eval"])
            df_fe.columns = ["Model", "Accuracy", "ROC-AUC", "Log-Loss", "Brier Score"]
            st.dataframe(
                df_fe.style.format({"Accuracy": "{:.2%}", "ROC-AUC": "{:.4f}", "Log-Loss": "{:.4f}", "Brier Score": "{:.4f}"}),
                width="stretch",
                hide_index=True,
            )

        cal_c1, cal_c2 = st.columns(2, gap="medium")
        with cal_c1:
            cal_fig = go.Figure()
            cal_fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect Calibration", line=dict(dash="dot", color="#94A3B8")))
            cal_colors = ["#94A3B8", "#38BDF8", "#22C55E"]
            for (m_name, pts), clr in zip(eval_report["calibration"].items(), cal_colors):
                cal_fig.add_trace(
                    go.Scatter(x=pts["mean_pred"], y=pts["frac_pos"], mode="lines+markers", name=m_name, line=dict(color=clr, width=2.5))
                )
            cal_fig.update_layout(
                title="<b>Probability Calibration Curve (2023–2025 Chase Test)</b>",
                height=340,
                margin=dict(l=16, r=16, t=48, b=16),
                paper_bgcolor="rgba(17, 24, 39, 0.75)",
                plot_bgcolor="rgba(15, 23, 42, 0.45)",
                xaxis=dict(title="Predicted Win Probability", range=[0, 1], gridcolor="rgba(148,163,184,0.12)"),
                yaxis=dict(title="Observed Win Rate", range=[0, 1], gridcolor="rgba(148,163,184,0.12)"),
                legend=dict(orientation="h", yanchor="bottom", y=-0.35, xanchor="center", x=0.5, font=dict(size=10)),
            )
            st.plotly_chart(cal_fig, width="stretch", config={"displayModeBar": False})

        with cal_c2:
            imp_df = models_bundle["chase" if is_chasing else "first"]["imp"]
            imp_fig = go.Figure(
                go.Bar(
                    x=imp_df["importance"] * 100,
                    y=imp_df["label"],
                    orientation="h",
                    marker_color="#38BDF8",
                    text=[f"{v*100:.1f}%" for v in imp_df["importance"]],
                    textposition="outside",
                )
            )
            imp_fig.update_layout(
                title=f"<b>Active Model Feature Importance ({'2nd Innings Chase' if is_chasing else '1st Innings'})</b>",
                height=340,
                margin=dict(l=16, r=42, t=48, b=16),
                paper_bgcolor="rgba(17, 24, 39, 0.75)",
                plot_bgcolor="rgba(15, 23, 42, 0.45)",
                xaxis=dict(title="Relative Weight (%)", range=[0, max(float(imp_df["importance"].max()) * 125, 30)], gridcolor="rgba(148,163,184,0.12)"),
            )
            st.plotly_chart(imp_fig, width="stretch", config={"displayModeBar": False})
