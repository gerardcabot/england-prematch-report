import json
import math
from bisect import bisect_right

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mplsoccer import Pitch

from build_up import (
    BOX_X,
    FINAL_THIRD_X,
    GAME_STATES,
    OWN_THIRD_X,
    PROCESSED_DIR,
    RAW_DIR,
    load_frames,
    load_match,
    match_teams,
    stage_of,
    visible_polygon,
)
from download_data import all_match_ids
from england_positions import TEAM, formation_label, load_events, surname, tag_actions
from match_timeline import goal_diff_before, goal_events, state_of
from possession_style import REGULAR_PERIODS, STAGES, direction_of, is_restart_pass
from possession_style_extras import position_group_of

CHECKS_DIR = PROCESSED_DIR.parent.parent / "output" / "checks"
RECEIPTS_FILE = PROCESSED_DIR / "central_circulation_360_receipts.csv"
PASSES_FILE = PROCESSED_DIR / "central_circulation_360_passes.csv"
SUMMARY_FILE = PROCESSED_DIR / "central_circulation_360_summary.csv"
MATCHES_OUT_FILE = PROCESSED_DIR / "central_circulation_360_england_matches.csv"
CONSISTENCY_FILE = PROCESSED_DIR / "central_circulation_360_england_consistency.csv"
PLAYERS_FILE = PROCESSED_DIR / "central_circulation_360_england_players.csv"
FORMATION_FILE = PROCESSED_DIR / "central_circulation_360_england_formation.csv"
SANITY_FILE = PROCESSED_DIR / "central_circulation_360_sanity_players.csv"

RECEIPT_X_RANGE = (50.0, BOX_X)
MIDDLE_THIRD = (OWN_THIRD_X, FINAL_THIRD_X)
NEIGHBOUR_RADIUS = 20.0
BETWEEN_MAIN_MIN = 2
BETWEEN_SENS_MIN = 1
BYPASS_MAIN_WIDTH = 5.0
BYPASS_WIDTHS = (3.0, 5.0, 8.0)
COVERAGE_MIN_SHARE = 0.8
MIN_N_REFERENCE = 30
MIN_N_MATCH = 15
GRID_STEP = 2.0
ACTOR_TOLERANCE = 2.0
FORWARD_GRID_STEP = 4.0
PITCH_LENGTH = 120.0
PITCH_WIDTH = 80.0
ON_BALL_REACH_TYPES = ("Pass", "Carry", "Ball Receipt*", "Dribble", "Shot")
MATES_AHEAD_BINS = ("0_2", "3_4", "5_plus")
POOLED_TEAM = "tournament_pooled"
POSITION_GROUPS = ("GK", "CB", "FB", "DM/CM", "Wide", "AM", "FW")


def disc_points(origin: tuple[float, float], radius: float, step: float = GRID_STEP) -> np.ndarray:
    offsets = np.arange(-radius, radius + 1e-9, step)
    grid_x, grid_y = np.meshgrid(offsets, offsets)
    points = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    points = points[np.hypot(points[:, 0], points[:, 1]) <= radius] + np.array(origin)
    return on_pitch(points)


def on_pitch(points: np.ndarray) -> np.ndarray:
    keep = (points[:, 0] >= 0) & (points[:, 0] <= PITCH_LENGTH) & (points[:, 1] >= 0) & (points[:, 1] <= PITCH_WIDTH)
    return points[keep]


def corridor_points(start: tuple[float, float], end: tuple[float, float], width: float) -> np.ndarray:
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy)
    if abs(dx) < 1e-9:
        return np.empty((0, 2))
    along = np.arange(0.0, 1.0 + 1e-9, min(GRID_STEP / length, 0.5))
    across = np.linspace(-width, width, 5)
    unit_normal = np.array([-dy, dx]) / length
    base = np.array(start) + np.outer(along, [dx, dy])
    points = (base[:, None, :] + across[None, :, None] * unit_normal[None, None, :]).reshape(-1, 2)
    low, high = sorted((start[0], end[0]))
    return on_pitch(points[(points[:, 0] > low) & (points[:, 0] < high)])


def forward_half_points(ball_x: float) -> np.ndarray:
    xs = np.arange(ball_x + FORWARD_GRID_STEP / 2, PITCH_LENGTH, FORWARD_GRID_STEP)
    ys = np.arange(FORWARD_GRID_STEP / 2, PITCH_WIDTH, FORWARD_GRID_STEP)
    grid_x, grid_y = np.meshgrid(xs, ys)
    return np.column_stack([grid_x.ravel(), grid_y.ravel()])


def visible_share(frame: dict, points: np.ndarray) -> float:
    if len(points) == 0:
        return np.nan
    polygon = visible_polygon(frame)
    if polygon is None:
        return 0.0
    return float(polygon.contains_points(points).mean())


def opponents_of(frame: dict) -> np.ndarray:
    return np.array(
        [p["location"][:2] for p in frame.get("freeze_frame", []) if not p["teammate"] and not p["keeper"]],
        dtype=float,
    ).reshape(-1, 2)


def teammates_ahead_of(frame: dict, ball_x: float) -> int:
    return sum(
        1
        for p in frame.get("freeze_frame", [])
        if p["teammate"] and not p["actor"] and not p["keeper"] and p["location"][0] > ball_x
    )


def neighbours_ahead_behind(frame: dict, origin: tuple[float, float]) -> tuple[int, int]:
    opponents = opponents_of(frame)
    if len(opponents) == 0:
        return 0, 0
    near = opponents[np.hypot(opponents[:, 0] - origin[0], opponents[:, 1] - origin[1]) <= NEIGHBOUR_RADIUS]
    return int((near[:, 0] > origin[0]).sum()), int((near[:, 0] < origin[0]).sum())


def bypassed_counts(frame: dict, start: tuple[float, float], end: tuple[float, float]) -> dict[float, int]:
    opponents = opponents_of(frame)
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy)
    low, high = sorted((start[0], end[0]))
    if len(opponents) == 0 or length == 0:
        return {width: 0 for width in BYPASS_WIDTHS}
    between = opponents[(opponents[:, 0] > low) & (opponents[:, 0] < high)]
    if len(between) == 0:
        return {width: 0 for width in BYPASS_WIDTHS}
    distance = np.abs(dx * (between[:, 1] - start[1]) - dy * (between[:, 0] - start[0])) / length
    return {width: int((distance <= width).sum()) for width in BYPASS_WIDTHS}


def reach_of(event: dict) -> float | None:
    kind = event["type"]["name"]
    if kind not in ON_BALL_REACH_TYPES or "location" not in event:
        return None
    x = event["location"][0]
    if kind == "Pass":
        details = event["pass"]
        return x if "outcome" in details else max(x, details["end_location"][0])
    if kind == "Carry":
        return max(x, event["carry"]["end_location"][0])
    if kind == "Ball Receipt*" and "outcome" in event.get("ball_receipt", {}):
        return None
    if kind == "Dribble" and event.get("dribble", {}).get("outcome", {}).get("name") != "Complete":
        return None
    return x


def possession_reach_index(events: list[dict]) -> dict[tuple, tuple[list[int], list[float], list[int]]]:
    grouped: dict[tuple, list[tuple[int, float, int]]] = {}
    for event in events:
        reach = reach_of(event)
        if reach is None:
            continue
        key = (event["team"]["name"], event["period"], event["possession"])
        grouped.setdefault(key, []).append((event["index"], reach, int(event["type"]["name"] == "Shot")))
    index: dict[tuple, tuple[list[int], list[float], list[int]]] = {}
    for key, items in grouped.items():
        items.sort()
        suffix_reach = [0.0] * len(items)
        suffix_shots = [0] * len(items)
        running_reach, running_shots = -1.0, 0
        for position in range(len(items) - 1, -1, -1):
            running_reach = max(running_reach, items[position][1])
            running_shots += items[position][2]
            suffix_reach[position], suffix_shots[position] = running_reach, running_shots
        index[key] = ([item[0] for item in items], suffix_reach, suffix_shots)
    return index


def followed_by(reach_index: dict, event: dict, inclusive: bool) -> tuple[bool, bool]:
    key = (event["team"]["name"], event["period"], event["possession"])
    if key not in reach_index:
        return False, False
    indices, suffix_reach, suffix_shots = reach_index[key]
    position = bisect_right(indices, event["index"] - 1 if inclusive else event["index"])
    if position >= len(indices):
        return False, False
    return suffix_reach[position] >= FINAL_THIRD_X, suffix_shots[position] > 0


def england_formations(match_id: int) -> dict[int, str | None]:
    tagged = tag_actions(load_events(match_id))
    return dict(zip(tagged["index"], tagged["active_formation"].map(lambda f: formation_label(f if isinstance(f, str) and f.isdigit() else None))))


def related_pass(event: dict, by_id: dict[str, dict]) -> dict | None:
    for related in event.get("related_events", []):
        candidate = by_id.get(related)
        if candidate is not None and candidate["type"]["name"] == "Pass":
            return candidate
    return None


def receipt_row(
    match_id: int, event: dict, frames: dict, by_id: dict, reach_index: dict, context: dict
) -> dict | None:
    if "outcome" in event.get("ball_receipt", {}) or event["period"] not in REGULAR_PERIODS:
        return None
    x, y = event["location"][:2]
    if not RECEIPT_X_RANGE[0] <= x < RECEIPT_X_RANGE[1]:
        return None
    source = related_pass(event, by_id)
    if source is not None and is_restart_pass(source):
        return None
    frame = frames.get(event["id"])
    entry, shot = followed_by(reach_index, event, inclusive=False)
    row = {
        **context,
        "period": event["period"],
        "index": event["index"],
        "event_id": event["id"],
        "player": event["player"]["name"],
        "position": event.get("position", {}).get("name"),
        "position_group": position_group_of(event.get("position", {}).get("name")),
        "x": x,
        "y": y,
        "under_pressure": bool(event.get("under_pressure", False)),
        "has_frame": frame is not None,
        "has_pass_frame": source is not None and source["id"] in frames,
        "region_visible_share": np.nan,
        "n_opp_ahead_20": np.nan,
        "n_opp_behind_20": np.nan,
        "entry_applicable": x < FINAL_THIRD_X,
        "followed_entry_final_third": entry,
        "followed_shot": shot,
    }
    if frame is not None:
        ahead, behind = neighbours_ahead_behind(frame, (x, y))
        row["region_visible_share"] = visible_share(frame, disc_points((x, y), NEIGHBOUR_RADIUS))
        row["n_opp_ahead_20"], row["n_opp_behind_20"] = ahead, behind
    return row


def pass_row(match_id: int, event: dict, frames: dict, reach_index: dict, context: dict) -> dict | None:
    details = event["pass"]
    x, y = event["location"][:2]
    if event["period"] not in REGULAR_PERIODS or is_restart_pass(event) or not MIDDLE_THIRD[0] <= x < MIDDLE_THIRD[1]:
        return None
    end = details["end_location"][:2]
    frame = frames.get(event["id"])
    entry, shot = followed_by(reach_index, event, inclusive=True)
    row = {
        **context,
        "period": event["period"],
        "index": event["index"],
        "event_id": event["id"],
        "player": event["player"]["name"],
        "position": event.get("position", {}).get("name"),
        "position_group": position_group_of(event.get("position", {}).get("name")),
        "x": x,
        "y": y,
        "end_x": end[0],
        "end_y": end[1],
        "direction": direction_of(details["angle"], details["length"]),
        "completed": "outcome" not in details,
        "under_pressure": bool(event.get("under_pressure", False)),
        "has_frame": frame is not None,
        "corridor_visible_share": np.nan,
        "forward_visible_share": np.nan,
        "teammates_ahead": np.nan,
        **{f"bypassed_{int(width)}yd": np.nan for width in BYPASS_WIDTHS},
        "followed_entry_final_third": entry,
        "followed_shot": shot,
    }
    if frame is not None:
        row["corridor_visible_share"] = visible_share(frame, corridor_points((x, y), (end[0], end[1]), BYPASS_MAIN_WIDTH))
        row["forward_visible_share"] = visible_share(frame, forward_half_points(x))
        row["teammates_ahead"] = teammates_ahead_of(frame, x)
        for width, count in bypassed_counts(frame, (x, y), (end[0], end[1])).items():
            row[f"bypassed_{int(width)}yd"] = count
    return row


def match_context(match_id: int, team: str, opponent: str, stage: str, goals: list[dict], index: int) -> dict:
    return {
        "match_id": match_id,
        "team": team,
        "opponent": opponent,
        "stage": stage,
        "game_state": state_of(goal_diff_before(goals, index)),
    }


def build_event_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    teams = match_teams()
    stages = stage_of()
    receipts: list[dict] = []
    passes: list[dict] = []
    for match_id in all_match_ids():
        events = load_match(match_id)
        frames = load_frames(match_id)
        by_id = {e["id"]: e for e in events}
        reach_index = possession_reach_index(events)
        goals = {team: goal_events(events, team) for team in teams[match_id]}
        opponents = dict(zip(teams[match_id], reversed(teams[match_id])))
        formations = england_formations(match_id) if TEAM in teams[match_id] else {}
        for event in events:
            kind = event["type"]["name"]
            if kind not in ("Ball Receipt*", "Pass"):
                continue
            team = event["team"]["name"]
            context = match_context(match_id, team, opponents[team], stages[match_id], goals[team], event["index"])
            if kind == "Ball Receipt*":
                row = receipt_row(match_id, event, frames, by_id, reach_index, context)
            else:
                row = pass_row(match_id, event, frames, reach_index, context)
            if row is None:
                continue
            row["formation"] = formations.get(event["index"]) if team == TEAM else None
            (receipts if kind == "Ball Receipt*" else passes).append(row)
    return add_derived_columns(pd.DataFrame(receipts), pd.DataFrame(passes))


def add_derived_columns(receipts: pd.DataFrame, passes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    receipts = receipts.assign(
        between_lines_main=(receipts["n_opp_ahead_20"] >= BETWEEN_MAIN_MIN) & (receipts["n_opp_behind_20"] >= BETWEEN_MAIN_MIN),
        between_lines_sens=(receipts["n_opp_ahead_20"] >= BETWEEN_SENS_MIN) & (receipts["n_opp_behind_20"] >= BETWEEN_SENS_MIN),
    )
    passes = passes.assign(
        mates_ahead_bin=pd.cut(passes["teammates_ahead"], bins=[-1, 2, 4, 20], labels=MATES_AHEAD_BINS).astype("object")
    )
    return receipts, passes


def mean_value(series: pd.Series) -> tuple[float, int]:
    return float(series.mean()), len(series)


def coverage_metrics(receipts: pd.DataFrame, passes: pd.DataFrame) -> dict[str, tuple[float, int]]:
    out: dict[str, tuple[float, int]] = {}
    completed = passes[passes["completed"]]
    scopes = (
        ("f_receipts", receipts, "region_visible_share"),
        ("g_completed_passes", completed, "corridor_visible_share"),
        ("h_passes", passes, "forward_visible_share"),
    )
    for name, table, region in scopes:
        if len(table) == 0:
            continue
        framed = table[table["has_frame"]]
        out[f"{name}_share_with_frame"] = mean_value(table["has_frame"])
        out[f"{name}_share_framed_and_region_ge80"] = (float((framed[region] >= COVERAGE_MIN_SHARE).sum() / len(table)), len(table))
        if len(framed):
            out[f"{name}_mean_region_visible_share"] = mean_value(framed[region].dropna())
            out[f"{name}_share_region_ge80_among_framed"] = (float((framed[region] >= COVERAGE_MIN_SHARE).mean()), len(framed))
    if len(receipts):
        out["f_receipts_share_with_pass_frame"] = mean_value(receipts["has_pass_frame"])
    return out


def receipt_metrics(framed: pd.DataFrame, suffix: str = "") -> dict[str, tuple[float, int]]:
    out: dict[str, tuple[float, int]] = {}
    if len(framed) == 0:
        return out
    out["f_mean_opp_ahead_20"] = mean_value(framed["n_opp_ahead_20"])
    out["f_mean_opp_behind_20"] = mean_value(framed["n_opp_behind_20"])
    for definition in ("main", "sens"):
        flag = framed[f"between_lines_{definition}"]
        out[f"f_share_between_lines_{definition}"] = mean_value(flag)
        for label, group in (("between", framed[flag]), ("not_between", framed[~flag])):
            if len(group) == 0:
                continue
            prefix = f"f_{definition}_{label}"
            out[f"{prefix}_share_under_pressure"] = mean_value(group["under_pressure"])
            out[f"{prefix}_share_shot"] = mean_value(group["followed_shot"])
            entry = group[group["entry_applicable"]]
            if len(entry):
                out[f"{prefix}_share_entry_final_third"] = mean_value(entry["followed_entry_final_third"])
    return {name + suffix: value for name, value in out.items()}


def pass_metrics(framed: pd.DataFrame, suffix: str = "", include_h: bool = True) -> dict[str, tuple[float, int]]:
    out: dict[str, tuple[float, int]] = {}
    completed = framed[framed["completed"]]
    if len(completed):
        for width in BYPASS_WIDTHS:
            column = completed[f"bypassed_{int(width)}yd"]
            tag = f"{int(width)}yd"
            out[f"g_mean_bypassed_{tag}"] = mean_value(column)
            out[f"g_share_bypass_ge1_{tag}"] = mean_value(column >= 1)
            out[f"g_share_bypass_ge2_{tag}"] = mean_value(column >= 2)
        main = completed[f"bypassed_{int(BYPASS_MAIN_WIDTH)}yd"]
        out["g_share_entry_final_third"] = mean_value(completed["followed_entry_final_third"])
        out["g_share_shot"] = mean_value(completed["followed_shot"])
        for label, group in (("bypass_ge1_5yd", completed[main >= 1]), ("bypass_0_5yd", completed[main == 0])):
            if len(group):
                out[f"g_{label}_share_entry_final_third"] = mean_value(group["followed_entry_final_third"])
    if include_h and len(framed):
        ahead = framed["teammates_ahead"]
        out["h_mean_teammates_ahead"] = mean_value(ahead)
        out["h_median_teammates_ahead"] = (float(ahead.median()), len(ahead))
        for label in MATES_AHEAD_BINS:
            out[f"h_share_mates_ahead_{label}"] = mean_value(framed["mates_ahead_bin"] == label)
    return {name + suffix: value for name, value in out.items()}


def metric_row(split_type: str, split_value: str, team: str, metric: str, value: float, n: int) -> dict:
    return {"split_type": split_type, "split_value": split_value, "team": team, "metric": metric, "value": float(value), "n": int(n)}


def covered(table: pd.DataFrame, region: str) -> pd.DataFrame:
    return table[table["has_frame"] & (table[region] >= COVERAGE_MIN_SHARE)]


def team_rows(team: str, split_type: str, split_value: str, receipts: pd.DataFrame, passes: pd.DataFrame, with_coverage: bool) -> list[dict]:
    framed_receipts = receipts[receipts["has_frame"]]
    framed_passes = passes[passes["has_frame"]]
    metrics = {**receipt_metrics(framed_receipts), **pass_metrics(framed_passes)}
    if with_coverage:
        metrics.update(coverage_metrics(receipts, passes))
        metrics.update(receipt_metrics(covered(receipts, "region_visible_share"), "_cov80"))
        cov_passes = passes[passes["has_frame"] & (passes["corridor_visible_share"] >= COVERAGE_MIN_SHARE)]
        metrics.update(pass_metrics(cov_passes, "_cov80", include_h=False))
        h_cov = covered(passes, "forward_visible_share")
        metrics.update({k + "_cov80": v for k, v in pass_metrics(h_cov).items() if k.startswith("h_")})
    return [metric_row(split_type, split_value, team, metric, value, n) for metric, (value, n) in metrics.items() if not np.isnan(value)]


def direction_rows(team: str, passes: pd.DataFrame) -> list[dict]:
    rows = []
    for direction in ("forward", "lateral", "backward", "short_sideways"):
        subset = passes[(passes["direction"] == direction) & passes["has_frame"]]
        rows.append(metric_row("direction", direction, team, "g_share_of_team_framed_passes", len(subset) / max(1, passes["has_frame"].sum()), int(passes["has_frame"].sum())))
        metrics = {k: v for k, v in pass_metrics(subset, include_h=False).items() if k.startswith("g_")}
        rows.extend(metric_row("direction", direction, team, m, v, n) for m, (v, n) in metrics.items() if not np.isnan(v))
    return rows


def position_group_rows(team: str, receipts: pd.DataFrame) -> list[dict]:
    framed = receipts[receipts["has_frame"]]
    between = framed[framed["between_lines_main"]]
    rows = []
    for group in POSITION_GROUPS:
        in_group = framed[framed["position_group"] == group]
        if len(between):
            rows.append(metric_row("position_group", group, team, "f_share_of_team_between_lines_receipts", (between["position_group"] == group).mean(), len(between)))
        if len(in_group):
            rows.append(metric_row("position_group", group, team, "f_share_of_group_receipts_between_lines", in_group["between_lines_main"].mean(), len(in_group)))
    return rows


def team_splits(receipts: pd.DataFrame, passes: pd.DataFrame, team: str) -> list[tuple[str, str, pd.DataFrame, pd.DataFrame, bool]]:
    own_receipts, own_passes = receipts[receipts["team"] == team], passes[passes["team"] == team]
    splits = [("all", "regular_time", own_receipts, own_passes, True)]
    for state in GAME_STATES:
        splits.append(("game_state", state, own_receipts[own_receipts["game_state"] == state], own_passes[own_passes["game_state"] == state], False))
    for stage in STAGES:
        splits.append(("stage", stage, own_receipts[own_receipts["stage"] == stage], own_passes[own_passes["stage"] == stage], False))
    return splits


def add_reference(rows: pd.DataFrame) -> pd.DataFrame:
    rows = rows.copy()
    eligible = rows["n"] >= MIN_N_REFERENCE
    keys = ["split_type", "split_value", "metric"]
    pool = rows[eligible & (rows["team"] != POOLED_TEAM)]
    grouped = pool.groupby(keys)["value"]
    stats = pd.DataFrame({"mean_24": grouped.mean(), "median_24": grouped.median(), "n_teams": grouped.size()}).reset_index()
    rows = rows.merge(stats, on=keys, how="left")
    rank = grouped.rank(ascending=False, method="min")
    rows["rank"] = np.nan
    rows.loc[rank.index.intersection(rows.index), "rank"] = rank
    rows.loc[~eligible | (rows["team"] == POOLED_TEAM), "rank"] = np.nan
    return rows


def build_summary(receipts: pd.DataFrame, passes: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for team in sorted(receipts["team"].unique()):
        for split_type, split_value, team_receipts, team_passes, with_coverage in team_splits(receipts, passes, team):
            rows.extend(team_rows(team, split_type, split_value, team_receipts, team_passes, with_coverage))
        own_receipts, own_passes = receipts[receipts["team"] == team], passes[passes["team"] == team]
        rows.extend(direction_rows(team, own_passes))
        rows.extend(position_group_rows(team, own_receipts))
    rows.extend(team_rows(POOLED_TEAM, "all", "regular_time", receipts, passes, True))
    rows.extend(direction_rows(POOLED_TEAM, passes))
    rows.extend(position_group_rows(POOLED_TEAM, receipts))
    table = add_reference(pd.DataFrame(rows))
    columns = ["split_type", "split_value", "team", "metric", "value", "n", "mean_24", "median_24", "rank", "n_teams"]
    return table[columns]


def england_match_rows(receipts: pd.DataFrame, passes: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    england_receipts, england_passes = receipts[receipts["team"] == TEAM], passes[passes["team"] == TEAM]
    for match_id in sorted(england_receipts["match_id"].unique()):
        match_receipts = england_receipts[england_receipts["match_id"] == match_id]
        match_passes = england_passes[england_passes["match_id"] == match_id]
        for row in team_rows(TEAM, "match", str(match_id), match_receipts, match_passes, True):
            row["opponent"] = match_receipts["opponent"].iloc[0]
            row["stage"] = match_receipts["stage"].iloc[0]
            rows.append(row)
    table = pd.DataFrame(rows)
    reference = summary[(summary["split_type"] == "all") & (summary["team"] == TEAM)][["metric", "value", "mean_24"]].rename(columns={"value": "england_all"})
    table = table.merge(reference, on="metric", how="left")
    table["valid"] = table["n"] >= MIN_N_MATCH
    table["above_mean_24"] = table["value"] > table["mean_24"]
    return table


def consistency_table(matches: pd.DataFrame) -> pd.DataFrame:
    valid = matches[matches["valid"]]
    grouped = valid.groupby("metric")
    out = pd.DataFrame(
        {
            "matches_valid": grouped.size(),
            "matches_above_mean_24": grouped["above_mean_24"].sum(),
            "england_all": grouped["england_all"].first(),
            "mean_24": grouped["mean_24"].first(),
            "min_match_value": grouped["value"].min(),
            "max_match_value": grouped["value"].max(),
        }
    ).reset_index()
    out["matches_total"] = matches["split_value"].nunique()
    return out


def players_table(receipts: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    england = receipts[(receipts["team"] == TEAM) & receipts["has_frame"]]
    between = england[england["between_lines_main"]]
    modal_group = england.groupby("player")["position_group"].agg(lambda s: s.mode().iloc[0])
    table = (
        england.groupby("player")
        .agg(n_receipts=("index", "size"), n_between_lines=("between_lines_main", "sum"), n_between_lines_sens=("between_lines_sens", "sum"))
        .reset_index()
    )
    table["position_group"] = table["player"].map(modal_group)
    table["share_of_england_between_lines"] = table["n_between_lines"] / len(between)
    table["share_of_own_receipts_between_lines"] = table["n_between_lines"] / table["n_receipts"]
    matches_with = between.groupby("player")["match_id"].nunique()
    table["matches_with_between_lines_receipt"] = table["player"].map(matches_with).fillna(0).astype(int)
    table["matches_played_with_framed_receipt"] = table["player"].map(england.groupby("player")["match_id"].nunique())
    group_rows = summary[(summary["split_type"] == "position_group") & (summary["team"] == TEAM)].pivot(index="split_value", columns="metric", values=["value", "mean_24", "rank"])
    group_pooled = summary[(summary["split_type"] == "position_group") & (summary["team"] == POOLED_TEAM)].set_index(["split_value", "metric"])["value"]
    for metric in ("f_share_of_team_between_lines_receipts", "f_share_of_group_receipts_between_lines"):
        short = metric.removeprefix("f_")
        table[f"group_england_{short}"] = table["position_group"].map(group_rows["value"][metric])
        table[f"group_mean_24_{short}"] = table["position_group"].map(group_rows["mean_24"][metric])
        table[f"group_rank_{short}"] = table["position_group"].map(group_rows["rank"][metric])
        table[f"group_pooled_tournament_{short}"] = table["position_group"].map(lambda g, m=metric: group_pooled.get((g, m), np.nan))
    table["player_display"] = table["player"].map(surname)
    return table.sort_values("n_between_lines", ascending=False).reset_index(drop=True)


def formation_table(receipts: pd.DataFrame, passes: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    england_receipts = receipts[(receipts["team"] == TEAM) & receipts["formation"].notna()]
    england_passes = passes[(passes["team"] == TEAM) & passes["formation"].notna()]
    rows = []
    for formation in sorted(england_passes["formation"].unique()):
        rows.extend(team_rows(TEAM, "formation", formation, england_receipts[england_receipts["formation"] == formation], england_passes[england_passes["formation"] == formation], False))
    table = pd.DataFrame(rows)
    reference = summary[(summary["split_type"] == "all") & (summary["team"] == TEAM)][["metric", "value", "mean_24", "rank"]].rename(columns={"value": "england_all", "rank": "england_all_rank"})
    return table.merge(reference, on="metric", how="left")


def raw_frame_check(match_id: int, event_id: str) -> dict:
    events = json.loads((RAW_DIR / "events" / f"{match_id}.json").read_text(encoding="utf-8"))
    event = next(e for e in events if e["id"] == event_id)
    frame = next(f for f in json.loads((RAW_DIR / "three-sixty" / f"{match_id}.json").read_text(encoding="utf-8")) if f["event_uuid"] == event_id)
    return {"event": event, "frame": frame}


def sanity_receipt(receipts: pd.DataFrame) -> tuple[pd.DataFrame, dict, plt.Figure]:
    chosen = receipts[(receipts["team"] == TEAM) & receipts["between_lines_main"] & receipts["has_frame"]].sort_values(["match_id", "index"]).iloc[0]
    raw = raw_frame_check(int(chosen["match_id"]), chosen["event_id"])
    origin = raw["event"]["location"][:2]
    listing = []
    for player in raw["frame"]["freeze_frame"]:
        x, y = player["location"][:2]
        distance = math.hypot(x - origin[0], y - origin[1])
        counts = (not player["teammate"]) and (not player["keeper"]) and distance <= NEIGHBOUR_RADIUS
        listing.append(
            {
                "check": "receipt",
                "match_id": int(chosen["match_id"]),
                "event_id": chosen["event_id"],
                "x": x,
                "y": y,
                "teammate": player["teammate"],
                "actor": player["actor"],
                "keeper": player["keeper"],
                "distance_to_receiver": distance,
                "side": "ahead" if x > origin[0] else "behind",
                "counts": counts,
            }
        )
    listing_table = pd.DataFrame(listing)
    counted = listing_table[listing_table["counts"]]
    raw_ahead, raw_behind = int((counted["side"] == "ahead").sum()), int((counted["side"] == "behind").sum())
    info = {
        "row": chosen.to_dict(),
        "raw_ahead": raw_ahead,
        "raw_behind": raw_behind,
        "matches_table": raw_ahead == chosen["n_opp_ahead_20"] and raw_behind == chosen["n_opp_behind_20"],
    }
    figure = draw_check(raw, listing_table, origin, None, "Between lines receipt (England)")
    return listing_table, info, figure


def sanity_bypass(passes: pd.DataFrame) -> tuple[pd.DataFrame, dict, plt.Figure]:
    pool = passes[(passes["team"] == TEAM) & passes["completed"] & (passes["bypassed_5yd"] >= 2) & passes["has_frame"]]
    chosen = pool.sort_values(["match_id", "index"]).iloc[0]
    raw = raw_frame_check(int(chosen["match_id"]), chosen["event_id"])
    start, end = raw["event"]["location"][:2], raw["event"]["pass"]["end_location"][:2]
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy)
    listing = []
    for player in raw["frame"]["freeze_frame"]:
        x, y = player["location"][:2]
        strictly_between = min(start[0], end[0]) < x < max(start[0], end[0])
        perpendicular = abs(dx * (y - start[1]) - dy * (x - start[0])) / length
        counts = (not player["teammate"]) and (not player["keeper"]) and strictly_between and perpendicular <= BYPASS_MAIN_WIDTH
        listing.append(
            {
                "check": "bypass",
                "match_id": int(chosen["match_id"]),
                "event_id": chosen["event_id"],
                "x": x,
                "y": y,
                "teammate": player["teammate"],
                "actor": player["actor"],
                "keeper": player["keeper"],
                "strictly_between_x": strictly_between,
                "perpendicular_distance": perpendicular,
                "counts": counts,
            }
        )
    listing_table = pd.DataFrame(listing)
    info = {"row": chosen.to_dict(), "raw_bypassed": int(listing_table["counts"].sum()), "matches_table": int(listing_table["counts"].sum()) == chosen["bypassed_5yd"]}
    figure = draw_check(raw, listing_table, start, end, "Bypass pass (England)")
    return listing_table, info, figure


def draw_check(raw: dict, listing: pd.DataFrame, origin: list[float], end: list[float] | None, title: str) -> plt.Figure:
    pitch = Pitch(pitch_type="statsbomb", line_color="#666666")
    figure, axis = pitch.draw(figsize=(10, 6.5))
    polygon = raw["frame"].get("visible_area") or []
    if len(polygon) >= 6:
        points = np.array(polygon).reshape(-1, 2)
        axis.fill(points[:, 0], points[:, 1], color="#cccccc", alpha=0.35, zorder=0)
    if end is None:
        axis.add_patch(plt.Circle(origin, NEIGHBOUR_RADIUS, fill=False, color="#d62728", linestyle="--"))
    else:
        axis.annotate("", xy=end, xytext=origin, arrowprops={"arrowstyle": "->", "color": "#d62728", "lw": 2})
    for _, player in listing.iterrows():
        colour = "#1f77b4" if player["teammate"] else "#ff7f0e"
        marker = "s" if player["keeper"] else "o"
        axis.scatter(player["x"], player["y"], c=colour, marker=marker, s=90 if player["counts"] else 45, edgecolors="black" if player["counts"] else "none", zorder=3)
    axis.scatter(*origin, c="black", marker="*", s=200, zorder=4)
    axis.set_title(f"{title}: orange = opponents (black edge = counted), blue = teammates, square = keeper", fontsize=10)
    return figure


def coverage_figure(summary: pd.DataFrame) -> plt.Figure:
    metrics = (
        ("f_receipts_share_with_frame", "F: receipts with frame"),
        ("g_completed_passes_share_with_frame", "G: passes with frame"),
        ("h_passes_share_with_frame", "H: passes with frame"),
        ("f_receipts_mean_region_visible_share", "F: region visible (mean)"),
        ("g_completed_passes_mean_region_visible_share", "G: region visible (mean)"),
        ("h_passes_mean_region_visible_share", "H: region visible (mean)"),
    )
    figure, axes = plt.subplots(2, 3, figsize=(13, 7), sharey=False)
    base = summary[(summary["split_type"] == "all") & (summary["team"] != POOLED_TEAM)]
    for axis, (metric, title) in zip(axes.ravel(), metrics):
        data = base[base["metric"] == metric].sort_values("value")
        colours = ["#d62728" if team == TEAM else "#8c8c8c" for team in data["team"]]
        axis.barh(data["team"], data["value"], color=colours)
        axis.set_title(title, fontsize=10)
        axis.tick_params(axis="y", labelsize=6)
    figure.tight_layout()
    return figure


def players_figure(players: pd.DataFrame) -> plt.Figure:
    top = players.head(12).iloc[::-1]
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.barh(top["player_display"], top["share_of_england_between_lines"], color="#d62728")
    for position, (share, count) in enumerate(zip(top["share_of_england_between_lines"], top["n_between_lines"])):
        axis.text(share, position, f" n={int(count)}", va="center", fontsize=8)
    axis.set_title("England: share of between-lines receipts (main definition)")
    figure.tight_layout()
    return figure


def actor_location_check() -> dict[str, tuple[int, float, int]]:
    checked: dict[str, list[float]] = {"Pass": [], "Ball Receipt* (completed)": [], "Ball Receipt* (incomplete)": []}
    for match_id in all_match_ids():
        frames = load_frames(match_id)
        for event in load_match(match_id):
            kind = event["type"]["name"]
            frame = frames.get(event["id"])
            if frame is None or kind not in ("Pass", "Ball Receipt*"):
                continue
            if kind == "Ball Receipt*":
                kind = "Ball Receipt* (incomplete)" if "outcome" in event.get("ball_receipt", {}) else "Ball Receipt* (completed)"
            actor = next(p for p in frame["freeze_frame"] if p["actor"])
            checked[kind].append(math.hypot(actor["location"][0] - event["location"][0], actor["location"][1] - event["location"][1]))
    return {kind: (len(d), float(np.percentile(d, 99)), int((np.array(d) > ACTOR_TOLERANCE).sum())) for kind, d in checked.items()}


def export() -> None:
    CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    receipts, passes = build_event_tables()
    receipts.to_csv(RECEIPTS_FILE, index=False)
    passes.to_csv(PASSES_FILE, index=False)
    summary = build_summary(receipts, passes)
    summary.to_csv(SUMMARY_FILE, index=False)
    matches = england_match_rows(receipts, passes, summary)
    matches.to_csv(MATCHES_OUT_FILE, index=False)
    consistency_table(matches).to_csv(CONSISTENCY_FILE, index=False)
    players = players_table(receipts, summary)
    players.to_csv(PLAYERS_FILE, index=False)
    formation_table(receipts, passes, summary).to_csv(FORMATION_FILE, index=False)
    receipt_listing, receipt_info, receipt_figure = sanity_receipt(receipts)
    bypass_listing, bypass_info, bypass_figure = sanity_bypass(passes)
    pd.concat([receipt_listing, bypass_listing], ignore_index=True).to_csv(SANITY_FILE, index=False)
    receipt_figure.savefig(CHECKS_DIR / "central_circulation_360_check_receipt.png", dpi=110)
    bypass_figure.savefig(CHECKS_DIR / "central_circulation_360_check_bypass.png", dpi=110)
    coverage_figure(summary).savefig(CHECKS_DIR / "central_circulation_360_coverage.png", dpi=110)
    players_figure(players).savefig(CHECKS_DIR / "central_circulation_360_players.png", dpi=110)
    print("receipt check:", {k: receipt_info[k] for k in ("raw_ahead", "raw_behind", "matches_table")}, receipt_info["row"]["event_id"])
    print("bypass check:", {k: bypass_info[k] for k in ("raw_bypassed", "matches_table")}, bypass_info["row"]["event_id"])
    print("actor-to-event distance (n, p99, n_over_tolerance):", actor_location_check())


if __name__ == "__main__":
    export()
