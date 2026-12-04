from __future__ import annotations

import os
import pickle
import warnings
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="IPL Powerplay Win Predictor",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Franchise metadata (all 14 teams present in dataset & ipl_model.pkl)
# ---------------------------------------------------------------------------
TEAM_META: dict[str, dict[str, str]] = {
    "Chennai Super Kings": {"short": "CSK", "color": "#FACC15", "bg": "rgba(250, 204, 21, 0.14)"},
    "Mumbai Indians": {"short": "MI", "color": "#38BDF8", "bg": "rgba(56, 189, 248, 0.14)"},
    "Royal Challengers Bangalore": {"short": "RCB", "color": "#F87171", "bg": "rgba(248, 113, 113, 0.14)"},
    "Kolkata Knight Riders": {"short": "KKR", "color": "#C084FC", "bg": "rgba(192, 132, 252, 0.14)"},
    "Sunrisers Hyderabad": {"short": "SRH", "color": "#FB923C", "bg": "rgba(251, 146, 60, 0.14)"},
    "Rajasthan Royals": {"short": "RR", "color": "#F472B6", "bg": "rgba(244, 114, 182, 0.14)"},
    "Delhi Daredevils": {"short": "DD", "color": "#60A5FA", "bg": "rgba(96, 165, 250, 0.14)"},
    "Kings XI Punjab": {"short": "KXIP", "color": "#EF4444", "bg": "rgba(239, 68, 68, 0.14)"},
    "Deccan Chargers": {"short": "DC", "color": "#94A3B8", "bg": "rgba(148, 163, 184, 0.14)"},
    "Gujarat Lions": {"short": "GL", "color": "#F59E0B", "bg": "rgba(245, 158, 11, 0.14)"},
    "Rising Pune Supergiant": {"short": "RPS", "color": "#E879F9", "bg": "rgba(232, 121, 249, 0.14)"},
    "Rising Pune Supergiants": {"short": "RPSG", "color": "#D946EF", "bg": "rgba(217, 70, 239, 0.14)"},
    "Pune Warriors": {"short": "PWI", "color": "#2DD4BF", "bg": "rgba(45, 212, 191, 0.14)"},
    "Kochi Tuskers Kerala": {"short": "KTK", "color": "#A78BFA", "bg": "rgba(167, 139, 250, 0.14)"},
}

TEAMS = list(TEAM_META.keys())

PRESETS = [
    {"label": "⚡ Flying Start (68/0)", "score": 68, "wickets": 0, "help": "Aggressive opening stand with no wickets lost"},
    {"label": "⚖️ Typical Start (45/1)", "score": 45, "wickets": 1, "help": "Matches the historical IPL 6-over average"},
    {"label": "🛡️ Recovery Mode (42/3)", "score": 42, "wickets": 3, "help": "Decent runs, but top order is under pressure"},
    {"label": "⚠️ Early Collapse (26/4)", "score": 26, "wickets": 4, "help": "Low runs and 4 wickets down inside 6 overs"},
]

INNINGS_MODES = ["Chasing a Target (2nd Innings)", "Batting First (1st Innings)"]


def format_team_name(team_name: str) -> str:
    return f"{TEAM_META[team_name]['short']} — {team_name}"


# ---------------------------------------------------------------------------
# Cached dataset & dual-innings matchup model loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_historical_analytics() -> dict[str, Any] | None:
    """Load and aggregate IPL 2008-2017 Powerplay, Target, & Head-to-Head stats once and cache."""
    matches_path = "matches (1).csv"
    deliveries_path = "deliveries (2).csv"
    if not (os.path.exists(matches_path) and os.path.exists(deliveries_path)):
        return None

    matches = pd.read_csv(
        matches_path,
        usecols=["id", "season", "team1", "team2", "winner"],
        dtype={"id": "int32", "season": "int16"},
    ).dropna(subset=["winner"])

    deliveries = pd.read_csv(
        deliveries_path,
        usecols=["match_id", "inning", "batting_team", "bowling_team", "over", "total_runs", "player_dismissed"],
        dtype={
            "match_id": "int32",
            "inning": "int8",
            "batting_team": "category",
            "bowling_team": "category",
            "over": "int8",
            "total_runs": "int8",
        },
    )

    # First-innings totals define the target (1st innings runs + 1) for 2nd-innings chases
    inn1_totals = deliveries[deliveries["inning"] == 1].groupby("match_id")["total_runs"].sum()

    pp = deliveries[(deliveries["over"] <= 6) & (deliveries["inning"].isin([1, 2]))].copy()
    pp["is_wicket"] = pp["player_dismissed"].notna().astype("int8")

    innings_pp = (
        pp.groupby(["match_id", "inning", "batting_team", "bowling_team"], observed=True, as_index=False)
        .agg(pp_runs=("total_runs", "sum"), pp_wkts=("is_wicket", "sum"))
    )

    merged = innings_pp.merge(matches[["id", "season", "winner"]], left_on="match_id", right_on="id", how="inner")
    merged["batting_team"] = merged["batting_team"].astype(str)
    merged["bowling_team"] = merged["bowling_team"].astype(str)
    merged["won"] = (merged["batting_team"] == merged["winner"].astype(str)).astype("int8")
    merged["run_rate"] = merged["pp_runs"] / 6.0
    merged["pressure"] = merged["pp_runs"] / (merged["pp_wkts"] + 1.0)
    merged["target"] = np.where(
        merged["inning"] == 2,
        merged["match_id"].map(inn1_totals).fillna(160) + 1,
        np.nan,
    )
    merged["runs_left"] = np.where(
        merged["inning"] == 2,
        np.maximum(merged["target"] - merged["pp_runs"], 0.0),
        np.nan,
    )
    merged["req_rr"] = np.where(merged["inning"] == 2, merged["runs_left"] / 14.0, np.nan)

    bat_stats = (
        merged.groupby("batting_team", as_index=False)
        .agg(
            bat_innings=("match_id", "count"),
            avg_pp_runs=("pp_runs", "mean"),
            avg_pp_wkts=("pp_wkts", "mean"),
            bat_win_rate=("won", "mean"),
        )
        .rename(columns={"batting_team": "team"})
    )
    bowl_stats = (
        merged.groupby("bowling_team", as_index=False)
        .agg(
            bowl_innings=("match_id", "count"),
            avg_pp_conceded=("pp_runs", "mean"),
            avg_pp_wkts_taken=("pp_wkts", "mean"),
            bowl_win_rate=("won", lambda s: 1.0 - float(s.mean())),
        )
        .rename(columns={"bowling_team": "team"})
    )
    team_stats = bat_stats.merge(bowl_stats, on="team", how="outer")
    team_stats["short"] = team_stats["team"].map(lambda t: TEAM_META.get(t, {}).get("short", t[:3].upper()))
    team_stats["color"] = team_stats["team"].map(lambda t: TEAM_META.get(t, {}).get("color", "#38BDF8"))

    bins = [-1, 34, 44, 54, 64, 200]
    labels = ["Under 35", "35–44", "45–54", "55–64", "65+"]
    merged["score_bracket"] = pd.cut(merged["pp_runs"], bins=bins, labels=labels)
    bracket_stats = (
        merged.groupby("score_bracket", observed=False, as_index=False)
        .agg(innings=("match_id", "count"), win_rate=("won", "mean"))
    )

    return {
        "innings": merged[
            [
                "inning",
                "batting_team",
                "bowling_team",
                "pp_runs",
                "pp_wkts",
                "target",
                "runs_left",
                "req_rr",
                "won",
                "run_rate",
                "pressure",
            ]
        ],
        "matches": matches[["team1", "team2", "winner"]],
        "team_stats": team_stats,
        "bracket_stats": bracket_stats,
        "avg_runs": float(merged["pp_runs"].mean()),
        "avg_rr": float(merged["run_rate"].mean()),
        "avg_pressure": float(merged["pressure"].mean()),
        "avg_target": float(merged.loc[merged["inning"] == 2, "target"].mean()),
        "total_innings": int(len(merged)),
    }


def _extract_grouped_importance(
    model: Pipeline, feature_cols: list[str], label_map: dict[str, str]
) -> pd.DataFrame:
    coefs = np.abs(model.named_steps["logisticregression"].coef_[0])
    raw_imp = pd.DataFrame({"feature": feature_cols, "weight": coefs})

    bat_mask = raw_imp["feature"].str.startswith("batting_team_")
    bowl_mask = raw_imp["feature"].str.startswith("bowling_team_")
    bat_weight = float(raw_imp.loc[bat_mask, "weight"].mean())
    bowl_weight = float(raw_imp.loc[bowl_mask, "weight"].mean())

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
def load_matchup_models() -> dict[str, Any]:
    """
    Train & cache both:
      - 'chase': 2nd-innings Batting vs Bowling model including Target, Runs Left, and Required Run Rate
      - 'first': 1st-innings Batting vs Bowling model (no target set yet)
    Falls back to ipl_model.pkl if CSV files are unavailable.
    """
    hist_data = load_historical_analytics()
    if hist_data is not None:
        df = hist_data["innings"]

        # 2nd-innings Chase Model (with Target Value)
        chase_df = df[df["inning"] == 2].copy()
        X_chase = pd.get_dummies(
            chase_df[
                [
                    "pp_runs",
                    "pp_wkts",
                    "run_rate",
                    "pressure",
                    "target",
                    "runs_left",
                    "req_rr",
                    "batting_team",
                    "bowling_team",
                ]
            ].rename(columns={"pp_runs": "current_score", "pp_wkts": "wickets_lost"}),
            dtype=np.float64,
        )
        chase_model: Pipeline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.5))
        chase_model.fit(X_chase, chase_df["won"].values)
        chase_cols = list(X_chase.columns)
        chase_imp = _extract_grouped_importance(
            chase_model,
            chase_cols,
            {
                "target": "Target Score",
                "runs_left": "Runs Needed (Target - Score)",
                "req_rr": "Required Run Rate (Overs 7–20)",
                "pressure": "Batting Cushion (Runs per Wicket)",
                "run_rate": "Powerplay Run Rate",
                "current_score": "Powerplay Score",
                "wickets_lost": "Wickets Lost",
            },
        )

        # 1st-innings Setting-a-Target Model
        first_df = df[df["inning"] == 1].copy()
        X_first = pd.get_dummies(
            first_df[["pp_runs", "pp_wkts", "run_rate", "pressure", "batting_team", "bowling_team"]].rename(
                columns={"pp_runs": "current_score", "pp_wkts": "wickets_lost"}
            ),
            dtype=np.float64,
        )
        first_model: Pipeline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.5))
        first_model.fit(X_first, first_df["won"].values)
        first_cols = list(X_first.columns)
        first_imp = _extract_grouped_importance(
            first_model,
            first_cols,
            {
                "pressure": "Batting Cushion (Runs per Wicket)",
                "run_rate": "Powerplay Run Rate",
                "current_score": "Powerplay Score",
                "wickets_lost": "Wickets Lost",
            },
        )

        return {
            "uses_matchup": True,
            "chase": {
                "model": chase_model,
                "cols": chase_cols,
                "col_index": {c: i for i, c in enumerate(chase_cols)},
                "imp": chase_imp,
            },
            "first": {
                "model": first_model,
                "cols": first_cols,
                "col_index": {c: i for i, c in enumerate(first_cols)},
                "imp": first_imp,
            },
        }

    # Fallback to pre-trained pickle if CSVs are absent
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InconsistentVersionWarning)
        with open("ipl_model.pkl", "rb") as f:
            fallback_model = pickle.load(f)

    feature_cols = list(fallback_model.feature_names_in_)
    raw_imp = pd.DataFrame({"feature": feature_cols, "importance": fallback_model.feature_importances_})
    team_mask = raw_imp["feature"].str.startswith("batting_team_")
    core_imp = raw_imp.loc[~team_mask].copy()
    core_imp["label"] = core_imp["feature"].map(
        {
            "pressure": "Batting Cushion (Runs per Wicket)",
            "run_rate": "Powerplay Run Rate",
            "current_score": "Powerplay Score",
            "wickets_lost": "Wickets Lost",
        }
    )
    grouped = pd.concat(
        [
            core_imp[["label", "importance"]],
            pd.DataFrame([{"label": "Batting Team Strength", "importance": float(raw_imp.loc[team_mask, "importance"].sum())}]),
        ],
        ignore_index=True,
    ).sort_values("importance", ascending=True)
    bundle = {
        "model": fallback_model,
        "cols": feature_cols,
        "col_index": {c: i for i, c in enumerate(feature_cols)},
        "imp": grouped,
    }
    return {"uses_matchup": False, "chase": bundle, "first": bundle}


def predict_matchup_batch(
    models_bundle: dict[str, Any],
    scores: np.ndarray,
    wickets: np.ndarray,
    batting_team: str,
    bowling_team: str,
    is_chasing: bool,
    target: int | None = None,
) -> np.ndarray:
    """Vectorized win-probability inference comparing Batting Team, Bowling Team, and optional Target."""
    key = "chase" if is_chasing else "first"
    spec = models_bundle[key]
    model = spec["model"]
    feature_cols = spec["cols"]
    col_index = spec["col_index"]

    n = len(scores)
    X = np.zeros((n, len(feature_cols)), dtype=np.float64)

    scores_f = np.asarray(scores, dtype=np.float64)
    wickets_f = np.asarray(wickets, dtype=np.float64)

    X[:, col_index["current_score"]] = scores_f
    X[:, col_index["wickets_lost"]] = wickets_f
    X[:, col_index["run_rate"]] = np.where(scores_f > 0, scores_f / 6.0, 0.0)
    X[:, col_index["pressure"]] = scores_f / (wickets_f + 1.0)

    if is_chasing and target is not None and "target" in col_index:
        target_f = float(target)
        runs_left_f = np.maximum(target_f - scores_f, 0.0)
        X[:, col_index["target"]] = target_f
        X[:, col_index["runs_left"]] = runs_left_f
        X[:, col_index["req_rr"]] = runs_left_f / 14.0

    bat_col = f"batting_team_{batting_team}"
    if bat_col in col_index:
        X[:, col_index[bat_col]] = 1.0

    bowl_col = f"bowling_team_{bowling_team}"
    if bowl_col in col_index:
        X[:, col_index[bowl_col]] = 1.0

    df_in = pd.DataFrame(X, columns=feature_cols)
    probs = model.predict_proba(df_in)[:, 1]

    # If the chasing team has already reached or exceeded the target, win probability is 100%
    if is_chasing and target is not None:
        probs = np.where(scores_f >= float(target), 1.0, probs)
    return probs


def get_head_to_head(
    hist: dict[str, Any] | None, bat_team: str, bowl_team: str
) -> tuple[int, int, int]:
    """Return (total_matches, bat_team_wins, bowl_team_wins) in IPL history."""
    if hist is None:
        return 0, 0, 0
    m = hist["matches"]
    mask = ((m["team1"] == bat_team) & (m["team2"] == bowl_team)) | (
        (m["team1"] == bowl_team) & (m["team2"] == bat_team)
    )
    h2h = m.loc[mask]
    total = int(len(h2h))
    bat_wins = int((h2h["winner"] == bat_team).sum())
    bowl_wins = int((h2h["winner"] == bowl_team).sum())
    return total, bat_wins, bowl_wins


def get_similar_historical_rate(
    hist: dict[str, Any] | None,
    score: int,
    wickets: int,
    is_chasing: bool,
    target: int | None,
) -> tuple[float | None, int]:
    """Find empirical IPL win rate for comparable Powerplays (incorporating Target when chasing)."""
    if hist is None:
        return None, 0
    df = hist["innings"]

    if is_chasing and target is not None:
        chase_df = df[df["inning"] == 2]
        exact_chase = chase_df[
            (chase_df["pp_runs"].between(score - 7, score + 7))
            & (chase_df["pp_wkts"] == wickets)
            & (chase_df["target"].between(target - 15, target + 15))
        ]
        if len(exact_chase) >= 5:
            return float(exact_chase["won"].mean()), int(len(exact_chase))
        near_chase = chase_df[
            (chase_df["pp_runs"].between(score - 10, score + 10))
            & (chase_df["pp_wkts"].between(wickets - 1, wickets + 1))
            & (chase_df["target"].between(target - 20, target + 20))
        ]
        if len(near_chase) >= 5:
            return float(near_chase["won"].mean()), int(len(near_chase))

    exact = df[(df["pp_runs"].between(score - 5, score + 5)) & (df["pp_wkts"] == wickets)]
    if len(exact) >= 8:
        return float(exact["won"].mean()), int(len(exact))
    nearby = df[(df["pp_runs"].between(score - 8, score + 8)) & (df["pp_wkts"].between(wickets - 1, wickets + 1))]
    if len(nearby) > 0:
        return float(nearby["won"].mean()), int(len(nearby))
    return None, 0


# ---------------------------------------------------------------------------
# Cached chart & matrix builders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def compute_matrix_probs(
    batting_team: str, bowling_team: str, is_chasing: bool, target: int | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute vectorized Score x Wickets probability matrix once per matchup & target."""
    _bundle = load_matchup_models()
    m_scores = np.arange(20, 86, 5)
    m_wickets = np.arange(0, 6)
    mesh_s, mesh_w = np.meshgrid(m_scores, m_wickets)
    flat_probs = (
        predict_matchup_batch(
            _bundle,
            mesh_s.ravel(),
            mesh_w.ravel(),
            batting_team,
            bowling_team,
            is_chasing=is_chasing,
            target=target,
        ).reshape(mesh_s.shape)
        * 100
    )
    return m_scores, m_wickets, flat_probs


@st.cache_data(show_spinner=False)
def build_history_figures(
    bat_team: str, bat_color: str, bat_short: str, bowl_team: str, bowl_color: str, bowl_short: str
) -> tuple[go.Figure, go.Figure] | None:
    """Build historical matchup comparison & score-bracket charts once per team pair."""
    _hist = load_historical_analytics()
    if _hist is None:
        return None

    team_stats = _hist["team_stats"].copy()
    bat_row = team_stats[team_stats["team"] == bat_team]
    bowl_row = team_stats[team_stats["team"] == bowl_team]

    comp_fig = go.Figure()
    if not bat_row.empty and not bowl_row.empty:
        metrics = ["Avg PP Runs<br>Scored", "Avg PP Runs<br>Conceded", "Overall Match<br>Win % (Bat)", "Overall Match<br>Win % (Bowl)"]
        bat_vals = [
            float(bat_row["avg_pp_runs"].iloc[0]),
            float(bat_row["avg_pp_conceded"].iloc[0]),
            float(bat_row["bat_win_rate"].iloc[0]) * 100,
            float(bat_row["bowl_win_rate"].iloc[0]) * 100,
        ]
        bowl_vals = [
            float(bowl_row["avg_pp_runs"].iloc[0]),
            float(bowl_row["avg_pp_conceded"].iloc[0]),
            float(bowl_row["bat_win_rate"].iloc[0]) * 100,
            float(bowl_row["bowl_win_rate"].iloc[0]) * 100,
        ]
        comp_fig.add_trace(
            go.Bar(
                name=f"{bat_short} (Batting)",
                x=metrics,
                y=bat_vals,
                marker_color=bat_color,
                text=[f"{v:.1f}" for v in bat_vals],
                textposition="outside",
            )
        )
        comp_fig.add_trace(
            go.Bar(
                name=f"{bowl_short} (Bowling)",
                x=metrics,
                y=bowl_vals,
                marker_color=bowl_color,
                text=[f"{v:.1f}" for v in bowl_vals],
                textposition="outside",
            )
        )
    comp_fig.update_layout(
        barmode="group",
        title=f"<b>{bat_short} vs {bowl_short}: Historical IPL Profile</b>",
        height=370,
        margin=dict(l=16, r=16, t=52, b=16),
        paper_bgcolor="rgba(17, 24, 39, 0.75)",
        plot_bgcolor="rgba(15, 23, 42, 0.45)",
        yaxis=dict(range=[0, 82], gridcolor="rgba(148,163,184,0.12)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)"),
    )

    b_df = _hist["bracket_stats"]
    bar_fig = go.Figure(
        go.Bar(
            x=b_df["score_bracket"].astype(str),
            y=b_df["win_rate"] * 100,
            text=[f"{r*100:.0f}%<br>({n} inn.)" for r, n in zip(b_df["win_rate"], b_df["innings"])],
            textposition="outside",
            marker_color=["#EF4444", "#F59E0B", "#38BDF8", "#22C55E", "#10B981"],
            hovertemplate="Score Range: %{x}<br>Batting Team Win Rate: %{y:.1f}%<extra></extra>",
        )
    )
    bar_fig.update_layout(
        title=f"<b>How Often Batting Teams Win by 6-Over Score</b> ({_hist['total_innings']} innings)",
        height=370,
        margin=dict(l=16, r=16, t=52, b=16),
        paper_bgcolor="rgba(17, 24, 39, 0.75)",
        plot_bgcolor="rgba(15, 23, 42, 0.45)",
        xaxis=dict(title="Powerplay Score Range (Runs)"),
        yaxis=dict(title="Batting Team Win Rate (%)", range=[0, 92], gridcolor="rgba(148,163,184,0.12)"),
    )
    return comp_fig, bar_fig


@st.cache_data(show_spinner=False)
def build_importance_figure(bat_color: str, bowl_color: str, is_chasing: bool) -> go.Figure:
    """Build feature importance bar chart for the active innings model."""
    _bundle = load_matchup_models()
    _grouped_imp = _bundle["chase" if is_chasing else "first"]["imp"]
    colors = []
    for lbl in _grouped_imp["label"]:
        if "Batting Team" in lbl:
            colors.append(bat_color)
        elif "Bowling Team" in lbl:
            colors.append(bowl_color)
        elif "Target" in lbl or "Needed" in lbl or "Required" in lbl:
            colors.append("#22C55E")
        else:
            colors.append("#38BDF8")

    imp_fig = go.Figure(
        go.Bar(
            x=_grouped_imp["importance"] * 100,
            y=_grouped_imp["label"],
            orientation="h",
            marker_color=colors,
            text=[f"{v*100:.1f}%" for v in _grouped_imp["importance"]],
            textposition="outside",
        )
    )
    imp_fig.update_layout(
        title="<b>What Drives the Matchup Prediction</b>",
        height=340,
        margin=dict(l=16, r=42, t=48, b=16),
        paper_bgcolor="rgba(17, 24, 39, 0.75)",
        plot_bgcolor="rgba(15, 23, 42, 0.45)",
        xaxis=dict(title="Relative Influence (%)", range=[0, 50], gridcolor="rgba(148,163,184,0.12)"),
        yaxis=dict(title=""),
    )
    return imp_fig


# ---------------------------------------------------------------------------
# Session state initialization & callbacks
# ---------------------------------------------------------------------------
if "bat_team" not in st.session_state:
    st.session_state.bat_team = "Chennai Super Kings"
if "bowl_team" not in st.session_state:
    st.session_state.bowl_team = "Mumbai Indians"
if "innings_mode" not in st.session_state:
    st.session_state.innings_mode = INNINGS_MODES[0]
if "target" not in st.session_state:
    st.session_state.target = 170
if "target_slider" not in st.session_state:
    st.session_state.target_slider = 170
if "target_input" not in st.session_state:
    st.session_state.target_input = 170
if "score" not in st.session_state:
    st.session_state.score = 48
if "score_slider" not in st.session_state:
    st.session_state.score_slider = 48
if "score_input" not in st.session_state:
    st.session_state.score_input = 48
if "wickets" not in st.session_state:
    st.session_state.wickets = 1


def _sync_score_from_slider() -> None:
    st.session_state.score = int(st.session_state.score_slider)
    st.session_state.score_input = int(st.session_state.score_slider)


def _sync_score_from_input() -> None:
    val = int(st.session_state.score_input)
    st.session_state.score = val
    st.session_state.score_slider = min(val, 120)


def _sync_target_from_slider() -> None:
    st.session_state.target = int(st.session_state.target_slider)
    st.session_state.target_input = int(st.session_state.target_slider)


def _sync_target_from_input() -> None:
    val = int(st.session_state.target_input)
    st.session_state.target = val
    st.session_state.target_slider = min(max(val, 60), 260)


def _apply_preset(score_val: int, wickets_val: int) -> None:
    st.session_state.score = score_val
    st.session_state.score_slider = min(score_val, 120)
    st.session_state.score_input = score_val
    st.session_state.wickets = wickets_val


def _swap_teams() -> None:
    st.session_state.bat_team, st.session_state.bowl_team = (
        st.session_state.bowl_team,
        st.session_state.bat_team,
    )


def _reset_defaults() -> None:
    st.session_state.bat_team = "Chennai Super Kings"
    st.session_state.bowl_team = "Mumbai Indians"
    st.session_state.innings_mode = INNINGS_MODES[0]
    st.session_state.target = 170
    st.session_state.target_slider = 170
    st.session_state.target_input = 170
    _apply_preset(48, 1)


if st.session_state.bowl_team == st.session_state.bat_team:
    st.session_state.bowl_team = next(t for t in TEAMS if t != st.session_state.bat_team)

# ---------------------------------------------------------------------------
# Load resources (cached)
# ---------------------------------------------------------------------------
models_bundle = load_matchup_models()
hist = load_historical_analytics()

bat_team = st.session_state.bat_team
bowl_team = st.session_state.bowl_team
bat_meta = TEAM_META[bat_team]
bowl_meta = TEAM_META[bowl_team]
bat_color = bat_meta["color"]
bowl_color = bowl_meta["color"]
bat_short = bat_meta["short"]
bowl_short = bowl_meta["short"]

# ---------------------------------------------------------------------------
# Sidebar: Helpful Quick Guide & Glossary
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 📖 Quick Guide")
    st.markdown(
        """
        **How to predict the winner:**
        1. Select the **Batting Team** and **Bowling Team**.
        2. Choose **2nd Innings (Chase)** to enter a **Target Value**, or **1st Innings** if batting first.
        3. Enter the **Runs** and **Wickets** after Over 6.
        """
    )
    st.divider()
    st.markdown("### 🏏 Cricket Terms")
    st.markdown(
        """
        - **Target Value**: Runs the chasing team must score in 20 overs to win.
        - **Required Run Rate (RRR)**: Runs needed per over in the remaining 14 overs (`Runs Left ÷ 14`).
        - **Powerplay**: First **6 overs** of a T20 innings.
        - **Batting Cushion**: Score relative to wickets lost (`Runs ÷ (Wickets + 1)`).
        """
    )
    st.divider()
    st.button("↺ Reset Matchup (CSK vs MI, Target 170)", on_click=_reset_defaults, width="stretch")
    engine_note = (
        "Calibrated Batting vs. Bowling Matchup Models trained on 1,266 IPL innings (2008–2017)."
        if models_bundle["uses_matchup"]
        else "Fallback pre-trained Powerplay model."
    )
    st.caption(engine_note)

# ---------------------------------------------------------------------------
# Custom CSS Styling
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <style>
        .block-container {{
            padding-top: 1.2rem;
            padding-bottom: 2rem;
            max-width: 1360px;
        }}
        .hero-card {{
            background: linear-gradient(115deg, {bat_meta['bg']} 0%, rgba(17, 24, 39, 0.94) 50%, {bowl_meta['bg']} 100%);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-left: 4px solid {bat_color};
            border-right: 4px solid {bowl_color};
            border-radius: 14px;
            padding: 1rem 1.35rem;
            margin-bottom: 0.9rem;
        }}
        .hero-title {{
            font-size: 1.68rem;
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
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            background: rgba(15, 23, 42, 0.75);
            color: #F8FAFC;
            border: 1px solid rgba(148, 163, 184, 0.3);
            margin-bottom: 0.45rem;
        }}
        .kpi-card {{
            background: rgba(17, 24, 39, 0.88);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 12px;
            padding: 0.9rem 1.05rem;
            height: 100%;
        }}
        .kpi-label {{
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #94A3B8;
            font-weight: 600;
        }}
        .kpi-value {{
            font-size: 1.6rem;
            font-weight: 800;
            color: #F8FAFC;
            margin-top: 0.2rem;
            line-height: 1.15;
        }}
        .kpi-delta {{
            font-size: 0.8rem;
            margin-top: 0.3rem;
            font-weight: 600;
        }}
        .verdict-banner {{
            border-radius: 12px;
            padding: 0.9rem 1.2rem;
            margin: 0.75rem 0 0.85rem 0;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 8px;
        }}
        .tip-card {{
            background: rgba(15, 23, 42, 0.75);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 10px;
            padding: 0.65rem 0.9rem;
            font-size: 0.86rem;
            color: #CBD5E1;
            height: 100%;
        }}
        .stTabs [data-baseweb="tab-list"] {{
            gap: 8px;
            background-color: rgba(17, 24, 39, 0.6);
            padding: 6px;
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.14);
        }}
        .stTabs [data-baseweb="tab"] {{
            border-radius: 8px;
            padding: 8px 16px;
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
target_pill = f" &bull; Target {int(st.session_state.target)}" if is_chasing_preview else " &bull; 1st Innings"
st.markdown(
    f"""
    <div class="hero-card">
        <span class="pill-badge">
            🏏 <span style="color:{bat_color};">{bat_short} (Batting)</span>
            &nbsp;vs&nbsp;
            <span style="color:{bowl_color};">{bowl_short} (Bowling)</span>
            &nbsp;&bull;&nbsp; Over 6.0 &bull; {int(st.session_state.score)}/{int(st.session_state.wickets)}{target_pill}
        </span>
        <h1 class="hero-title">IPL Powerplay Match Winner Predictor</h1>
        <div class="hero-sub">
            Compare both batting and bowling teams with your target score and 6-over Powerplay progress to predict the match winner.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Main-Page Interactive Matchup & Target Controls
# ---------------------------------------------------------------------------
with st.container(border=True):
    innings_mode = st.radio(
        "Match Situation",
        INNINGS_MODES,
        key="innings_mode",
        horizontal=True,
        help="Choose 'Chasing a Target' to enter the 2nd-innings target score, or 'Batting First' for 1st innings.",
    )
    is_chasing = innings_mode == INNINGS_MODES[0]

    c_teams, c_runs, c_wkts_target = st.columns([4.2, 4.2, 3.6], gap="medium")

    with c_teams:
        selected_bat = st.selectbox(
            "1. Batting Team (Required)",
            TEAMS,
            key="bat_team",
            format_func=format_team_name,
            help="Team batting in the Powerplay (overs 1–6).",
        )
        bowl_options = [t for t in TEAMS if t != selected_bat]
        if st.session_state.bowl_team not in bowl_options:
            st.session_state.bowl_team = bowl_options[0]

        selected_bowl = st.selectbox(
            "2. Bowling Team (Required)",
            bowl_options,
            key="bowl_team",
            format_func=format_team_name,
            help="Opposing team bowling in the Powerplay (overs 1–6).",
        )
        st.button(
            "⇄ Swap Batting & Bowling Teams",
            on_click=_swap_teams,
            width="stretch",
            help="Flip which team is batting and which team is bowling.",
        )

    with c_runs:
        st.slider(
            f"3. {TEAM_META[selected_bat]['short']} Score After 6 Overs",
            min_value=0,
            max_value=120,
            key="score_slider",
            on_change=_sync_score_from_slider,
            help="Drag to adjust runs scored in the first 6 overs, or type an exact number below.",
        )
        r_col1, r_col2 = st.columns([2, 3])
        with r_col1:
            st.number_input(
                "Exact Runs",
                min_value=0,
                max_value=220,
                step=1,
                key="score_input",
                on_change=_sync_score_from_input,
            )
        with r_col2:
            st.caption("IPL 6-over avg: **45 runs**")
            st.caption(f"Current pace: **{int(st.session_state.score) / 6.0:.2f} RPO**")

        st.slider(
            "4. Wickets Lost",
            min_value=0,
            max_value=10,
            key="wickets",
            help="How many wickets the batting team lost during the first 6 overs.",
        )

    with c_wkts_target:
        if is_chasing:
            st.slider(
                "5. Target Score (Runs to Win)",
                min_value=60,
                max_value=260,
                key="target_slider",
                on_change=_sync_target_from_slider,
                help="Total runs required by the batting team in 20 overs to win the match.",
            )
            t_col1, t_col2 = st.columns([2, 3])
            with t_col1:
                st.number_input(
                    "Exact Target",
                    min_value=1,
                    max_value=320,
                    step=1,
                    key="target_input",
                    on_change=_sync_target_from_input,
                )
            with t_col2:
                runs_needed_preview = max(int(st.session_state.target) - int(st.session_state.score), 0)
                req_rr_preview = runs_needed_preview / 14.0
                st.caption(f"Need **{runs_needed_preview} runs** in 14 overs")
                st.caption(f"Required rate: **{req_rr_preview:.2f} RPO**")
        else:
            st.info(
                "**1st Innings Mode**\n\n"
                "No target is set yet. Switch to **Chasing a Target (2nd Innings)** above anytime to enter a target score."
            )

        wkts_left = 10 - int(st.session_state.wickets)
        if int(st.session_state.wickets) <= 1:
            st.caption(f"🟢 {wkts_left} wickets in hand (full depth)")
        elif int(st.session_state.wickets) <= 3:
            st.caption(f"🟡 {wkts_left} wickets in hand (balanced)")
        else:
            st.caption(f"🔴 {wkts_left} wickets in hand (heavy loss)")

# Refresh active variables after widgets
bat_team = selected_bat
bowl_team = selected_bowl
bat_meta = TEAM_META[bat_team]
bowl_meta = TEAM_META[bowl_team]
bat_color = bat_meta["color"]
bowl_color = bowl_meta["color"]
bat_short = bat_meta["short"]
bowl_short = bowl_meta["short"]

# Quick scenario presets
st.caption("Try a quick Powerplay scenario:")
preset_cols = st.columns(len(PRESETS))
for idx, p in enumerate(PRESETS):
    with preset_cols[idx]:
        st.button(
            p["label"],
            key=f"preset_{idx}",
            help=p["help"],
            width="stretch",
            on_click=_apply_preset,
            args=(p["score"], p["wickets"]),
        )

score = int(st.session_state.score)
wickets = int(st.session_state.wickets)
target_val = int(st.session_state.target) if is_chasing else None
run_rate = score / 6.0 if score > 0 else 0.0
pressure = score / (wickets + 1.0)
runs_left = max(target_val - score, 0) if target_val is not None else None
req_rr = (runs_left / 14.0) if runs_left is not None else None

# ---------------------------------------------------------------------------
# Core Prediction Comparing Both Batting & Bowling Teams (+ Target when chasing)
# ---------------------------------------------------------------------------
next_wkt = min(wickets + 1, 10)
batch_scores = np.array([score, score + 10, score])
batch_wickets = np.array([wickets, wickets, next_wkt])
batch_probs = predict_matchup_batch(
    models_bundle,
    batch_scores,
    batch_wickets,
    bat_team,
    bowl_team,
    is_chasing=is_chasing,
    target=target_val,
)

bat_prob = float(batch_probs[0])
bowl_prob = 1.0 - bat_prob
bat_prob_plus10 = float(batch_probs[1])
bat_prob_next_wkt = float(batch_probs[2])

if bat_prob >= 0.50:
    winner_team = bat_team
    winner_short = bat_short
    winner_color = bat_color
    winner_bg = bat_meta["bg"]
    winner_prob = bat_prob
    winner_role = "Chasing Team" if is_chasing else "Batting Team"
else:
    winner_team = bowl_team
    winner_short = bowl_short
    winner_color = bowl_color
    winner_bg = bowl_meta["bg"]
    winner_prob = bowl_prob
    winner_role = "Defending Team" if is_chasing else "Bowling Team"

margin_pts = abs(bat_prob - bowl_prob) * 100
if winner_prob >= 0.65:
    edge_label = "Strong Favorite"
    edge_icon = "🏆"
elif winner_prob >= 0.55:
    edge_label = "Clear Edge"
    edge_icon = "📈"
else:
    edge_label = "Slight Edge (Close Contest)"
    edge_icon = "⚖️"

h2h_total, h2h_bat_wins, h2h_bowl_wins = get_head_to_head(hist, bat_team, bowl_team)
if h2h_total > 0:
    h2h_summary = f"IPL Head-to-Head ({h2h_total} matches): <b>{bat_short} {h2h_bat_wins}</b> – <b>{h2h_bowl_wins} {bowl_short}</b>"
else:
    h2h_summary = f"No prior IPL meetings between {bat_short} and {bowl_short} (2008–2017)."

chase_phrase = (
    f"chasing <strong>{target_val}</strong> from {score}/{wickets}"
    if is_chasing
    else f"batting first at {score}/{wickets}"
)

st.markdown(
    f"""
    <div class="verdict-banner" style="background:{winner_bg}; border:1px solid {winner_color}66;">
        <div style="font-size:1.05rem; font-weight:700; color:#F8FAFC;">
            {edge_icon} Projected Winner: <span style="color:{winner_color};">{winner_team} ({winner_prob*100:.1f}%)</span>
            &mdash; <span style="font-size:0.9rem; color:#E2E8F0;">{edge_label} ({winner_role}) with {bat_short} {chase_phrase}</span>
        </div>
        <div style="font-size:0.86rem; color:#CBD5E1;">{h2h_summary}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if is_chasing and target_val is not None and score >= target_val:
    st.success(f"🎉 {bat_team} has already reached the target of {target_val} runs!")
elif wickets > 6:
    st.warning(f"⚠️ Heavy Powerplay collapse ({score}/{wickets}) puts {bowl_team} firmly in control.")

# Plain-English "What Happens Next?" cards
tip1, tip2, tip3 = st.columns(3, gap="small")
plus10_diff = (bat_prob_plus10 - bat_prob) * 100
next_wkt_diff = (bat_prob_next_wkt - bat_prob) * 100
hist_rate, hist_n = get_similar_historical_rate(hist, score, wickets, is_chasing, target_val)

with tip1:
    st.markdown(
        f"""
        <div class="tip-card">
            <strong>🚀 If {bat_short} scored +10 runs ({score+10}/{wickets}):</strong><br/>
            {bat_short} win chance moves to <strong style="color:{bat_color};">{bat_prob_plus10*100:.1f}%</strong>
            ({plus10_diff:+.1f} pts vs {bowl_short})
        </div>
        """,
        unsafe_allow_html=True,
    )
with tip2:
    if wickets < 10:
        wkt_msg = (
            f"{bowl_short} win chance rises to <strong style='color:{bowl_color};'>{(1-bat_prob_next_wkt)*100:.1f}%</strong> "
            f"({-next_wkt_diff:+.1f} pts)"
        )
    else:
        wkt_msg = f"{bat_short} have lost all 10 wickets."
    st.markdown(
        f"""
        <div class="tip-card">
            <strong>⚡ If {bowl_short} take 1 more wicket ({score}/{next_wkt}):</strong><br/>
            {wkt_msg}
        </div>
        """,
        unsafe_allow_html=True,
    )
with tip3:
    if hist_rate is not None:
        scope_lbl = f"~{score}/{wickets}, Target ~{target_val}" if is_chasing else f"~{score}/{wickets}"
        hist_text = f"Chasing/batting teams won <strong style='color:#38BDF8;'>{hist_rate*100:.0f}%</strong> across {hist_n} IPL games ({scope_lbl})"
    else:
        avg_runs = hist["avg_runs"] if hist else 45.1
        diff_avg = score - avg_runs
        hist_text = f"Score is <strong>{abs(diff_avg):.1f} runs {'above' if diff_avg >= 0 else 'below'}</strong> IPL average ({avg_runs:.0f})"
    st.markdown(
        f"""
        <div class="tip-card">
            <strong>📊 Historical Benchmark:</strong><br/>
            {hist_text}
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Top KPI Strip
# ---------------------------------------------------------------------------
avg_rr = hist["avg_rr"] if hist else 7.51
rr_delta = run_rate - avg_rr

k1, k2, k3, k4 = st.columns(4)

with k1:
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top:3px solid {winner_color};">
            <div class="kpi-label">Predicted Winner</div>
            <div class="kpi-value" style="color:{winner_color};">{winner_short} &bull; {winner_prob*100:.1f}%</div>
            <div class="kpi-delta" style="color:#CBD5E1;">
                Leads by {margin_pts:.1f} pts ({winner_role})
            </div>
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
            <div class="kpi-delta" style="color:#94A3B8;">
                Score {score}/{wickets} &bull; {run_rate:.2f} RPO
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with k3:
    if is_chasing and runs_left is not None and req_rr is not None:
        rrr_clr = "#22C55E" if run_rate >= req_rr else "#F59E0B"
        st.markdown(
            f"""
            <div class="kpi-card" style="border-top:3px solid {bowl_color};">
                <div class="kpi-label">Target & Required Rate</div>
                <div class="kpi-value" style="color:#F8FAFC;">{runs_left} <span style="font-size:0.95rem;color:#94A3B8;">off 84b</span></div>
                <div class="kpi-delta" style="color:{rrr_clr};">
                    Target {target_val} &bull; Need {req_rr:.2f} RPO ({bowl_short} {bowl_prob*100:.1f}%)
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="kpi-card" style="border-top:3px solid {bowl_color};">
                <div class="kpi-label">{bowl_short} (Bowling) Win %</div>
                <div class="kpi-value" style="color:{bowl_color};">{bowl_prob*100:.1f}%</div>
                <div class="kpi-delta" style="color:#94A3B8;">
                    Conceded {run_rate:.2f} RPO ({rr_delta:+.2f} vs avg)
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with k4:
    if h2h_total > 0:
        h2h_val = f"{bat_short} {h2h_bat_wins}–{h2h_bowl_wins} {bowl_short}"
        h2h_sub = f"Across {h2h_total} IPL meetings (2008–2017)"
    else:
        h2h_val = "No Prior Match"
        h2h_sub = "Different IPL eras"
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Head-to-Head Record</div>
            <div class="kpi-value" style="color:#38BDF8;">{h2h_val}</div>
            <div class="kpi-delta" style="color:#94A3B8;">{h2h_sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Primary Visual Row: Win Split + Matchup Crossover Curve
# ---------------------------------------------------------------------------
col_left, col_right = st.columns([5, 7], gap="medium")

with col_left:
    split_fig = go.Figure()
    split_fig.add_trace(
        go.Bar(
            y=["Win Split"],
            x=[bat_prob * 100],
            name=f"{bat_short} (Bat)",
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
            y=["Win Split"],
            x=[bowl_prob * 100],
            name=f"{bowl_short} (Bowl)",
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
        title=dict(
            text=f"<b>Head-to-Head Win Split: {bat_short} vs {bowl_short}</b>",
            font=dict(size=14, color="#E2E8F0"),
        ),
        height=105,
        margin=dict(l=12, r=12, t=42, b=8),
        paper_bgcolor="rgba(17, 24, 39, 0.75)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        xaxis=dict(range=[0, 100], visible=False),
        yaxis=dict(visible=False),
    )
    st.plotly_chart(split_fig, width="stretch", config={"displayModeBar": False})

    sub_caption = (
        f"{winner_role} &bull; {score}/{wickets} chasing {target_val}"
        if is_chasing
        else f"{winner_role} &bull; {score}/{wickets} after 6 overs"
    )
    gauge_fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=winner_prob * 100,
            number={"suffix": "%", "font": {"size": 42, "color": "#F8FAFC"}},
            delta={
                "reference": 50,
                "increasing": {"color": winner_color},
                "suffix": "%",
            },
            title={
                "text": f"<b>Projected Winner: {winner_short}</b><br><span style='font-size:12px;color:#94A3B8;'>{sub_caption}</span>",
                "font": {"size": 15, "color": "#E2E8F0"},
            },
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
                "threshold": {
                    "line": {"color": "#F8FAFC", "width": 2},
                    "thickness": 0.75,
                    "value": 50,
                },
            },
        )
    )
    gauge_fig.update_layout(
        height=275,
        margin=dict(l=22, r=22, t=58, b=8),
        paper_bgcolor="rgba(17, 24, 39, 0.75)",
        font={"family": "sans-serif"},
    )
    st.plotly_chart(gauge_fig, width="stretch", config={"displayModeBar": False})

with col_right:
    score_grid = np.arange(10, 96, 2)
    wicket_lines = sorted(set([0, 1, 2, wickets]))
    palette = {0: "#22C55E", 1: "#38BDF8", 2: "#F59E0B", 3: "#F87171"}

    grid_scores = np.tile(score_grid, len(wicket_lines))
    grid_wickets = np.repeat(wicket_lines, len(score_grid))
    grid_probs = predict_matchup_batch(
        models_bundle,
        grid_scores,
        grid_wickets,
        bat_team,
        bowl_team,
        is_chasing=is_chasing,
        target=target_val,
    )

    curve_fig = go.Figure()
    curve_fig.add_hline(y=50, line_dash="dot", line_color="rgba(148,163,184,0.45)", annotation_text="50% Toss-up")

    breakeven_score = None
    for i, w in enumerate(wicket_lines):
        start = i * len(score_grid)
        end = start + len(score_grid)
        y_vals = grid_probs[start:end] * 100
        is_active = w == wickets
        clr = bat_color if is_active else palette.get(w, "#94A3B8")
        if is_active:
            above = np.where(y_vals >= 50.0)[0]
            if len(above) > 0:
                breakeven_score = int(score_grid[above[0]])

        curve_fig.add_trace(
            go.Scatter(
                x=score_grid,
                y=y_vals,
                mode="lines",
                name=f"{bat_short} ({w} wkt{'s' if w != 1 else ''}{' - Current' if is_active else ''})",
                line=dict(
                    color=clr,
                    width=3.5 if is_active else 1.6,
                    dash="solid" if is_active else "dash",
                ),
                opacity=1.0 if is_active else 0.68,
                hovertemplate=f"{bat_short} Score: %{{x}}<br>{bat_short} Win %: %{{y:.1f}}%<extra></extra>",
            )
        )

        if is_active:
            curve_fig.add_trace(
                go.Scatter(
                    x=score_grid,
                    y=100.0 - y_vals,
                    mode="lines",
                    name=f"{bowl_short} Win % ({w} wkt{'s' if w != 1 else ''})",
                    line=dict(color=bowl_color, width=3.0, dash="dot"),
                    hovertemplate=f"Score: %{{x}}<br>{bowl_short} Win %: %{{y:.1f}}%<extra></extra>",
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

    be_note = (
        f" &bull; {bat_short} favored at {breakeven_score}+ runs"
        if breakeven_score is not None
        else f" &bull; {bowl_short} favored across standard scores"
    )
    target_sub = f"Target {target_val} &bull; " if is_chasing else ""
    curve_fig.update_layout(
        title=dict(
            text=f"<b>{bat_short} vs {bowl_short}: Win Chance Crossover</b><br><span style='font-size:12px;color:#94A3B8;'>{target_sub}At {wickets} wkt{'s' if wickets != 1 else ''}{be_note}</span>",
            font=dict(size=15, color="#E2E8F0"),
        ),
        height=392,
        margin=dict(l=16, r=16, t=58, b=16),
        paper_bgcolor="rgba(17, 24, 39, 0.75)",
        plot_bgcolor="rgba(15, 23, 42, 0.45)",
        xaxis=dict(title=f"{bat_short} 6-Over Score (Runs)", gridcolor="rgba(148,163,184,0.12)", range=[10, 96]),
        yaxis=dict(title="Win Chance (%)", gridcolor="rgba(148,163,184,0.12)", range=[0, 100]),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1,
            font=dict(size=10.5),
            bgcolor="rgba(0,0,0,0)",
        ),
        hovermode="x unified",
    )
    st.plotly_chart(curve_fig, width="stretch", config={"displayModeBar": False})

# ---------------------------------------------------------------------------
# Lower Deep-Dive Tabs
# ---------------------------------------------------------------------------
tab_matrix, tab_history, tab_model = st.tabs(
    ["🎯 Score vs. Wickets Guide", "🤝 Head-to-Head & Past Trends", "🔍 How Prediction Works"]
)

with tab_matrix:
    target_desc = f" (Target {target_val})" if is_chasing else " (1st Innings)"
    st.caption(
        f"Shows {bat_short}'s win chance against {bowl_short}{target_desc} for any 6-over score & wickets combination. "
        f"The white square marks your current score."
    )
    m_scores, m_wickets, flat_probs = compute_matrix_probs(bat_team, bowl_team, is_chasing, target_val)

    heatmap_fig = go.Figure(
        data=go.Heatmap(
            z=flat_probs,
            x=[f"{s}" for s in m_scores],
            y=[f"{w} wkt{'s' if w != 1 else ''}" for w in m_wickets],
            colorscale=[
                [0.0, "#7F1D1D"],
                [0.35, "#B45309"],
                [0.5, "#1E293B"],
                [0.65, "#0369A1"],
                [1.0, "#15803D"],
            ],
            zmin=0,
            zmax=100,
            text=np.round(flat_probs, 0).astype(int),
            texttemplate="%{text}%",
            textfont={"size": 11, "color": "#F8FAFC"},
            colorbar=dict(title=f"{bat_short} Win %", ticksuffix="%"),
            hovertemplate=f"Score: %{{x}} runs<br>Wickets: %{{y}}<br>{bat_short} Win %: %{{z:.1f}}%<extra></extra>",
        )
    )

    nearest_s = int(m_scores[np.argmin(np.abs(m_scores - score))])
    nearest_w = int(np.clip(wickets, 0, 5))
    heatmap_fig.add_trace(
        go.Scatter(
            x=[f"{nearest_s}"],
            y=[f"{nearest_w} wkt{'s' if nearest_w != 1 else ''}"],
            mode="markers",
            marker=dict(size=18, color="rgba(0,0,0,0)", line=dict(width=3, color="#FFFFFF"), symbol="square"),
            name="Current",
            hoverinfo="skip",
            showlegend=False,
        )
    )

    heatmap_fig.update_layout(
        title=f"<b>{bat_short} Win % vs {bowl_short}{target_desc}</b>",
        height=370,
        margin=dict(l=20, r=20, t=48, b=20),
        paper_bgcolor="rgba(17, 24, 39, 0.75)",
        plot_bgcolor="rgba(15, 23, 42, 0.45)",
        xaxis=dict(title=f"{bat_short} 6-Over Score (Runs)"),
        yaxis=dict(title="Wickets Lost", autorange="reversed"),
    )
    st.plotly_chart(heatmap_fig, width="stretch", config={"displayModeBar": False})

with tab_history:
    st.caption(f"Side-by-side IPL track record (2008–2017) comparing {bat_team} and {bowl_team}.")
    hist_figs = build_history_figures(bat_team, bat_color, bat_short, bowl_team, bowl_color, bowl_short)
    if hist_figs is None:
        st.info("Historical dataset CSVs (`matches (1).csv`, `deliveries (2).csv`) were not found in the workspace.")
    else:
        comp_fig, bar_fig = hist_figs
        h_col1, h_col2 = st.columns(2, gap="medium")
        with h_col1:
            st.plotly_chart(comp_fig, width="stretch", config={"displayModeBar": False})
        with h_col2:
            st.plotly_chart(bar_fig, width="stretch", config={"displayModeBar": False})

with tab_model:
    st.caption(
        "The matchup model weighs the Target & Required Run Rate (when chasing), scoring pace, wickets lost, and each team's batting/bowling record."
    )
    m_col1, m_col2 = st.columns([6, 4], gap="medium")
    with m_col1:
        imp_fig = build_importance_figure(bat_color, bowl_color, is_chasing)
        st.plotly_chart(imp_fig, width="stretch", config={"displayModeBar": False})

    with m_col2:
        st.markdown("#### Current Matchup Inputs")
        rows_preview = [
            {"Input": "Match Situation", "Value": innings_mode},
            {"Input": "Batting Team", "Value": format_team_name(bat_team)},
            {"Input": "Bowling Team", "Value": format_team_name(bowl_team)},
            {"Input": "6-Over Score", "Value": f"{score} runs"},
            {"Input": "Wickets Lost", "Value": f"{wickets} ({10 - wickets} left)"},
            {"Input": "Scoring Speed", "Value": f"{run_rate:.2f} runs/over"},
        ]
        if is_chasing and target_val is not None and runs_left is not None and req_rr is not None:
            rows_preview.extend(
                [
                    {"Input": "Target Score", "Value": f"{target_val} runs"},
                    {"Input": "Runs Needed", "Value": f"{runs_left} off 14 overs"},
                    {"Input": "Required Rate", "Value": f"{req_rr:.2f} runs/over"},
                ]
            )
        rows_preview.append({"Input": "Projected Winner", "Value": f"{winner_short} ({winner_prob*100:.1f}%)"})

        st.dataframe(pd.DataFrame(rows_preview), width="stretch", hide_index=True)
