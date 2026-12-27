import json
import math
from typing import Callable

import numpy as np
import pandas as pd

from build_up import (
    FINAL_THIRD_X,
    GAME_STATES,
    METRES_PER_YARD,
    OWN_THIRD_X,
    PROCESSED_DIR,
    is_counted_location,
    is_long_wyscout,
    is_progressive,
    load_match,
    match_teams,
    split_possessions,
    stage_of,
    timestamp_seconds,
)
from download_data import MATCHES_FILE, all_match_ids
from england_positions import MAX_PERIOD, TEAM
from match_timeline import goal_diff_before, goal_events, state_of

STOPPAGE_TYPES = frozenset(
    {
        "Substitution",
        "Injury Stoppage",
        "Player Off",
        "Player On",
        "Tactical Shift",
        "Bad Behaviour",
        "Referee Ball-Drop",
        "Half End",
        "Half Start",
        "Starting XI",
    }
)
RESTART_PASS_TYPES = frozenset({"Throw-in", "Free Kick", "Corner", "Goal Kick", "Kick Off"})
RESTART_PLAY_PATTERNS = frozenset({"From Corner", "From Free Kick", "From Throw In", "From Goal Kick", "From Kick Off"})
NON_REGAIN_PLAY_PATTERNS = RESTART_PLAY_PATTERNS | {"Other"}
COUNTER_PLAY_PATTERN = "From Counter"
TRANSITION_WINDOW_SECONDS = 5.0
DURATION_EDGES = (10.0, 20.0, 45.0)
DURATION_BANDS = ("short", "medium", "long", "very_long")
PASS_BAND_EDGES = (3, 6, 10)
PASS_BANDS = ("0_2", "3_5", "6_9", "10_plus")
START_THIRDS = ("own", "middle", "final")
LATERAL_MIN_YARDS = 12.0 / METRES_PER_YARD
FORWARD_ANGLE = math.pi / 4
BACKWARD_ANGLE = 3 * math.pi / 4
DIRECTIONS = ("forward", "lateral", "backward", "short_sideways")
HEIGHTS = {"Ground Pass": "ground", "Low Pass": "low", "High Pass": "high"}
STAGES = ("group", "knockout")
REGULAR_PERIODS = (1, 2)
EXTRA_TIME_PERIODS = (3, 4)
MIN_COMPARE_MINUTES = 90.0
POSSESSIONS_FILE = PROCESSED_DIR / "possession_style_possessions.csv"
PASSES_FILE = PROCESSED_DIR / "possession_style_passes.csv"
SUMMARY_FILE = PROCESSED_DIR / "possession_style_summary.csv"
FLIPPED_STATE = {"losing": "winning", "winning": "losing", "drawing": "drawing"}
Point = tuple[float, float]


def is_restart_pass(event: dict) -> bool:
    return event["type"]["name"] == "Pass" and event["pass"].get("type", {}).get("name") in RESTART_PASS_TYPES


def live_and_raw_seconds(chain: list[dict]) -> tuple[float, float]:
    ordered = sorted(chain, key=lambda e: e["index"])
    times = [timestamp_seconds(e) for e in ordered]
    live = 0.0
    for position in range(len(ordered) - 1):
        current, following = ordered[position], ordered[position + 1]
        if current["type"]["name"] in STOPPAGE_TYPES or following["type"]["name"] in STOPPAGE_TYPES:
            continue
        if is_restart_pass(following):
            continue
        live += times[position + 1] - times[position]
    last_duration = ordered[-1].get("duration", 0.0) or 0.0
    return live + last_duration, times[-1] + last_duration - times[0]


def controlled_point(event: dict) -> Point | None:
    kind = event["type"]["name"]
    if kind == "Pass":
        return tuple(event["pass"]["end_location"][:2]) if "outcome" not in event["pass"] else None
    if kind == "Carry":
        return tuple(event["carry"]["end_location"][:2])
    if kind == "Ball Receipt*":
        return tuple(event["location"][:2]) if "outcome" not in event.get("ball_receipt", {}) else None
    if kind == "Shot":
        return tuple(event["location"][:2])
    if kind == "Dribble":
        return tuple(event["location"][:2]) if event["dribble"]["outcome"]["name"] == "Complete" else None
    return None


def ball_path_end(event: dict) -> list[float] | None:
    kind = event["type"]["name"]
    if kind == "Pass" and "outcome" not in event["pass"]:
        return event["pass"]["end_location"]
    if kind == "Carry":
        return event["carry"]["end_location"]
    return None


def ball_path_segment(event: dict) -> float:
    end = ball_path_end(event)
    if end is None:
        return 0.0
    return float(np.hypot(end[0] - event["location"][0], end[1] - event["location"][1]))


def ball_path_gain(event: dict) -> float:
    end = ball_path_end(event)
    return 0.0 if end is None else float(end[0] - event["location"][0])


def third_of(x: float) -> str:
    if x < OWN_THIRD_X:
        return START_THIRDS[0]
    return START_THIRDS[2] if x >= FINAL_THIRD_X else START_THIRDS[1]


def band_of(value: float, edges: tuple, labels: tuple[str, ...]) -> str:
    return labels[sum(value >= edge for edge in edges)]


def direction_of(angle: float, length: float) -> str:
    if abs(angle) <= FORWARD_ANGLE:
        return DIRECTIONS[0]
    if abs(angle) >= BACKWARD_ANGLE:
        return DIRECTIONS[2]
    return DIRECTIONS[1] if length > LATERAL_MIN_YARDS else DIRECTIONS[3]


def shots_summary(owner_events: list[dict]) -> tuple[bool, float]:
    shots = [e for e in owner_events if e["type"]["name"] == "Shot"]
    open_play_xg = sum(s["shot"].get("statsbomb_xg", 0.0) for s in shots if s["shot"]["type"]["name"] != "Penalty")
    return bool(shots), open_play_xg


def possession_row(
    match_id: int, chain: list[dict], team: str, opponent: str, stage: str, goals: list[dict], previous_owner: str | None
) -> dict | None:
    ordered = sorted(chain, key=lambda e: e["index"])
    owner_events = [e for e in ordered if e["team"]["name"] == team]
    counted = [e for e in owner_events if is_counted_location(e)]
    if not counted:
        return None
    first = ordered[0]
    first_owner = owner_events[0]
    live, raw = live_and_raw_seconds(ordered)
    passes = [e for e in owner_events if e["type"]["name"] == "Pass"]
    completed = [e for e in passes if "outcome" not in e["pass"]]
    play_pattern = first["play_pattern"]["name"]
    in_play_start = not is_restart_pass(first_owner) and play_pattern not in NON_REGAIN_PLAY_PATTERNS
    open_play = in_play_start and previous_owner not in (None, team)
    transition = min(TRANSITION_WINDOW_SECONDS, live) if open_play else 0.0
    points = [p for p in (controlled_point(e) for e in owner_events) if p is not None]
    x_start = counted[0]["location"][0]
    x_end = points[-1][0] if points else np.nan
    x_gain = x_end - x_start
    path = sum(ball_path_segment(e) for e in owner_events)
    path_gain = sum(ball_path_gain(e) for e in owner_events)
    deep = False
    for event in owner_events:
        kind = event["type"]["name"]
        if kind == "Pass" and "outcome" not in event["pass"]:
            end = event["pass"]["end_location"]
        elif kind == "Carry":
            end = event["carry"]["end_location"]
        else:
            continue
        if event["location"][0] < FINAL_THIRD_X <= end[0]:
            deep = True
    shot, np_xg = shots_summary(owner_events)
    return {
        "match_id": match_id,
        "team": team,
        "opponent": opponent,
        "stage": stage,
        "period": first["period"],
        "possession": first["possession"],
        "extra_time": first["period"] in EXTRA_TIME_PERIODS,
        "game_state": state_of(goal_diff_before(goals, first["index"])),
        "start_minute": first["minute"] + first["second"] / 60,
        "play_pattern": play_pattern,
        "start_third": third_of(x_start),
        "n_passes": len(passes),
        "n_completed_passes": len(completed),
        "live_seconds": live,
        "raw_seconds": raw,
        "duration_band": band_of(live, DURATION_EDGES, DURATION_BANDS),
        "pass_band": band_of(len(passes), PASS_BAND_EDGES, PASS_BANDS),
        "open_play_regain": open_play,
        "from_counter": play_pattern == COUNTER_PLAY_PATTERN,
        "transition_seconds": transition,
        "control_seconds": live - transition,
        "x_start": x_start,
        "x_end": x_end,
        "x_gain": x_gain,
        "ball_path_yards": path,
        "directness": max(path_gain, 0.0) / path if path > 0 else np.nan,
        "pace_to_goal": x_gain / live if live > 0 else np.nan,
        "deep_progression": deep,
        "reaches_final_third": any(p[0] >= FINAL_THIRD_X for p in points),
        "ends_in_shot": shot,
        "np_xg": np_xg,
    }


def pass_row(match_id: int, event: dict, team: str, opponent: str, stage: str, goals: list[dict], start_thirds: dict) -> dict:
    details = event["pass"]
    start, end = event["location"][:2], details["end_location"][:2]
    length = details["length"]
    height = details["height"]["name"]
    completed = "outcome" not in details
    restart = details.get("type", {}).get("name") in RESTART_PASS_TYPES
    possession_key = (event["period"], event["possession"])
    owner_third = start_thirds.get(possession_key) if event["possession_team"]["name"] == team else None
    return {
        "match_id": match_id,
        "team": team,
        "opponent": opponent,
        "period": event["period"],
        "extra_time": event["period"] in EXTRA_TIME_PERIODS,
        "possession": event["possession"],
        "possession_start_third": owner_third,
        "game_state": state_of(goal_diff_before(goals, event["index"])),
        "stage": stage,
        "x": start[0],
        "y": start[1],
        "end_x": end[0],
        "end_y": end[1],
        "length_yards": length,
        "height": height,
        "completed": completed,
        "direction": direction_of(details["angle"], length),
        "long_wyscout": is_long_wyscout(length, height),
        "progressive_wyscout": completed and details.get("type", {}).get("name") != "Throw-in" and is_progressive(start, end),
        "switch": bool(details.get("switch", False)),
        "through_ball": details.get("technique", {}).get("name") == "Through Ball" or bool(details.get("through_ball", False)),
        "in_final_third_start": start[0] >= FINAL_THIRD_X,
        "restart": restart,
    }


def state_minutes(events: list[dict], goals: list[dict]) -> list[dict]:
    rows = []
    for period in range(1, MAX_PERIOD + 1):
        starts = [e for e in events if e["type"]["name"] == "Half Start" and e["period"] == period]
        ends = [e for e in events if e["type"]["name"] == "Half End" and e["period"] == period]
        if not (starts and ends):
            continue
        begin = starts[0]["minute"] + starts[0]["second"] / 60
        finish = ends[0]["minute"] + ends[0]["second"] / 60
        diff = sum(1 if g["owner"] == "england" else -1 for g in goals if g["period"] < period)
        cursor = begin
        for goal in sorted((g for g in goals if g["period"] == period), key=lambda g: g["index"]):
            rows.append({"period": period, "game_state": state_of(diff), "minutes": goal["clock"] - cursor})
            cursor = goal["clock"]
            diff += 1 if goal["owner"] == "england" else -1
        rows.append({"period": period, "game_state": state_of(diff), "minutes": finish - cursor})
    return rows


def build_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    teams = match_teams()
    stages = stage_of()
    possession_rows: list[dict] = []
    pass_rows: list[dict] = []
    minute_rows: list[dict] = []
    for match_id in all_match_ids():
        events = load_match(match_id)
        sides = {team: (opponent, goal_events(events, team)) for team, opponent in zip(teams[match_id], reversed(teams[match_id]))}
        stage = stages[match_id]
        start_thirds: dict[str, dict] = {team: {} for team in sides}
        previous_owner: str | None = None
        for _, chain in split_possessions(events):
            for period in sorted({e["period"] for e in chain}):
                part = [e for e in chain if e["period"] == period]
                owner = part[0]["possession_team"]["name"]
                opponent, goals = sides[owner]
                row = possession_row(match_id, part, owner, opponent, stage, goals, previous_owner)
                if row is not None:
                    possession_rows.append(row)
                    start_thirds[owner][(period, part[0]["possession"])] = row["start_third"]
                    previous_owner = owner
        for event in events:
            if event["type"]["name"] != "Pass":
                continue
            team = event["team"]["name"]
            opponent, goals = sides[team]
            pass_rows.append(pass_row(match_id, event, team, opponent, stage, goals, start_thirds[team]))
        for team, (opponent, goals) in sides.items():
            for row in state_minutes(events, goals):
                minute_rows.append({"match_id": match_id, "team": team, "opponent": opponent, "stage": stage, **row})
    return pd.DataFrame(possession_rows), pd.DataFrame(pass_rows), pd.DataFrame(minute_rows)


def share(mask: pd.Series) -> float:
    return float(mask.mean()) if len(mask) else np.nan


def possession_metrics(poss: pd.DataFrame) -> dict[str, tuple[float, int]]:
    n = len(poss)
    out: dict[str, tuple[float, int]] = {}
    if n == 0:
        return out
    live_minutes = poss["live_seconds"].sum() / 60
    out["passes_per_possession_mean"] = (poss["n_passes"].mean(), n)
    out["passes_per_possession_median"] = (poss["n_passes"].median(), n)
    out["live_seconds_per_possession_mean"] = (poss["live_seconds"].mean(), n)
    out["live_seconds_per_possession_median"] = (poss["live_seconds"].median(), n)
    out["tempo_passes_per_live_minute"] = (poss["n_passes"].sum() / live_minutes if live_minutes > 0 else np.nan, n)
    for band in DURATION_BANDS:
        out[f"share_duration_{band}"] = (share(poss["duration_band"] == band), n)
    for band in PASS_BANDS:
        out[f"share_pass_band_{band}"] = (share(poss["pass_band"] == band), n)
    path = poss[poss["ball_path_yards"] > 0]
    out["directness"] = (path["directness"].mean(), len(path))
    out["directness_median"] = (path["directness"].median(), len(path))
    pace = poss[(poss["live_seconds"] > 0) & poss["pace_to_goal"].notna()]
    out["pace_to_goal"] = (pace["pace_to_goal"].mean(), len(pace))
    out["deep_progression_share"] = (share(poss["deep_progression"]), n)
    total_live = poss["live_seconds"].sum()
    out["time_in_control_share"] = (poss["control_seconds"].sum() / total_live if total_live > 0 else np.nan, n)
    out["time_in_transition_share"] = (poss["transition_seconds"].sum() / total_live if total_live > 0 else np.nan, n)
    out["transition_possession_rate"] = (share(poss["open_play_regain"]), n)
    out["from_counter_share"] = (share(poss["from_counter"]), n)
    total_raw = poss["raw_seconds"].sum()
    out["live_vs_raw_ratio"] = (total_live / total_raw if total_raw > 0 else np.nan, n)
    out["reach_final_third_share"] = (share(poss["reaches_final_third"]), n)
    out["ends_in_shot_share"] = (share(poss["ends_in_shot"]), n)
    out["np_xg_per_possession"] = (poss["np_xg"].mean(), n)
    for column, bands in (("duration_band", DURATION_BANDS), ("pass_band", PASS_BANDS)):
        for band in bands:
            cell = poss[poss[column] == band]
            if len(cell):
                out[f"reach_final_third_{column}_{band}"] = (share(cell["reaches_final_third"]), len(cell))
                out[f"ends_in_shot_{column}_{band}"] = (share(cell["ends_in_shot"]), len(cell))
                out[f"np_xg_per_possession_{column}_{band}"] = (cell["np_xg"].mean(), len(cell))
    return out


def pass_metrics(passes: pd.DataFrame) -> dict[str, tuple[float, int]]:
    n = len(passes)
    out: dict[str, tuple[float, int]] = {}
    if n == 0:
        return out
    out["pass_completion"] = (share(passes["completed"]), n)
    for direction in DIRECTIONS:
        cell = passes[passes["direction"] == direction]
        out[f"share_direction_{direction}"] = (len(cell) / n, n)
        if direction != "short_sideways" and len(cell):
            out[f"completion_direction_{direction}"] = (share(cell["completed"]), len(cell))
    out["share_progressive"] = (share(passes["progressive_wyscout"]), n)
    out["mean_pass_length"] = (passes["length_yards"].mean(), n)
    for name, column in (("long", "long_wyscout"), ("switch", "switch"), ("through_ball", "through_ball")):
        cell = passes[passes[column]]
        out[f"share_{name}"] = (len(cell) / n, n)
        if len(cell):
            out[f"completion_{name}"] = (share(cell["completed"]), len(cell))
    for height, label in HEIGHTS.items():
        cell = passes[passes["height"] == height]
        out[f"share_height_{label}"] = (len(cell) / n, n)
        if len(cell):
            out[f"completion_height_{label}"] = (share(cell["completed"]), len(cell))
    return out


def tilt_metric(own: pd.DataFrame, opponent: pd.DataFrame) -> dict[str, tuple[float, int]]:
    own_count = int((own["in_final_third_start"] & ~own["restart"]).sum())
    opponent_count = int((opponent["in_final_third_start"] & ~opponent["restart"]).sum())
    total = own_count + opponent_count
    return {"field_tilt": (own_count / total if total else np.nan, total)}


def perspective_passes(passes: pd.DataFrame) -> pd.DataFrame:
    own = passes.assign(subject=passes["team"], is_own=True, state=passes["game_state"])
    other = passes.assign(
        subject=passes["opponent"], is_own=False, state=passes["game_state"].map(FLIPPED_STATE), possession_start_third=None
    )
    return pd.concat([own, other], ignore_index=True)


def split_specs(match_ids: list[int]) -> list[tuple[str, str, Callable, bool]]:
    regular = lambda d: d["period"].isin(REGULAR_PERIODS)
    specs: list[tuple[str, str, Callable, bool]] = [
        ("all", "regular_time", regular, True),
        ("all", "all_periods_1_4", lambda d: d["period"] > 0, True),
        ("all", "extra_time", lambda d: d["period"].isin(EXTRA_TIME_PERIODS), True),
    ]
    for state in GAME_STATES:
        specs.append(("game_state", state, lambda d, s=state: regular(d) & (d["state"] == s), True))
    for stage in STAGES:
        specs.append(("stage", stage, lambda d, s=stage: regular(d) & (d["stage"] == s), True))
    for third in START_THIRDS:
        specs.append(("start_third", third, lambda d, t=third: regular(d) & (d["possession_start_third"] == t), False))
    for match_id in match_ids:
        specs.append(("match", str(match_id), lambda d, m=match_id: regular(d) & (d["match_id"] == m), True))
    return specs


def rows_for_spec(
    split_type: str,
    split_value: str,
    keep: Callable,
    with_tilt: bool,
    poss: pd.DataFrame,
    persp: pd.DataFrame,
    minutes: pd.DataFrame,
) -> list[dict]:
    poss_view = poss.assign(state=poss["game_state"], possession_start_third=poss["start_third"])
    poss_slice = poss_view[keep(poss_view)]
    persp_slice = persp[keep(persp)]
    minutes_view = minutes.assign(state=minutes["game_state"])
    minutes_slice = minutes_view[keep(minutes_view)] if split_type != "start_third" else minutes_view.iloc[0:0]
    minutes_by_team = minutes_slice.groupby("team")["minutes"].sum()
    rows = []
    for team in sorted(poss["team"].unique()):
        team_poss = poss_slice[poss_slice["team"] == team]
        team_persp = persp_slice[persp_slice["subject"] == team]
        own = team_persp[team_persp["is_own"] & (team_persp["team"] == team)]
        metrics = {**possession_metrics(team_poss), **pass_metrics(own)}
        if with_tilt:
            metrics.update(tilt_metric(own, team_persp[~team_persp["is_own"]]))
        minutes_value = float(minutes_by_team.get(team, np.nan)) if split_type != "start_third" else np.nan
        if len(team_poss) and minutes_value and minutes_value > 0:
            metrics["possessions_per_90"] = (len(team_poss) / minutes_value * 90, len(team_poss))
        for metric, (value, n) in metrics.items():
            if value is not None and not (isinstance(value, float) and np.isnan(value)):
                rows.append(
                    {
                        "split_type": split_type,
                        "split_value": split_value,
                        "team": team,
                        "metric": metric,
                        "value": float(value),
                        "n": int(n),
                        "minutes": minutes_value,
                    }
                )
    return rows


def add_reference(rows: pd.DataFrame) -> pd.DataFrame:
    rows = rows.copy()
    min_minutes = np.where(rows["split_value"] == "extra_time", 0.0, MIN_COMPARE_MINUTES)
    eligible = rows["minutes"].isna() | (rows["minutes"] >= min_minutes)
    rows["ref_group"] = np.where(rows["split_type"] == "match", "match", rows["split_value"])
    keys = ["split_type", "ref_group", "metric"]
    pool = rows[eligible]
    grouped = pool.groupby(keys)["value"]
    stats = pd.DataFrame(
        {"mean_24": grouped.mean(), "median_24": grouped.median(), "n_teams": grouped.size()}
    ).reset_index()
    rows = rows.merge(stats, on=keys, how="left")
    rank = pool.assign(rank=grouped.rank(ascending=False, method="min"))["rank"]
    rows["rank"] = rank.reindex(rows.index)
    rows.loc[~eligible.values, ["rank"]] = np.nan
    return rows.drop(columns="ref_group")


def build_summary(poss: pd.DataFrame, passes: pd.DataFrame, minutes: pd.DataFrame) -> pd.DataFrame:
    matches = json.loads(MATCHES_FILE.read_text(encoding="utf-8"))
    labels = {
        m["match_id"]: f"{m['match_date']} {m['away_team']['away_team_name'] if m['home_team']['home_team_name'] == TEAM else m['home_team']['home_team_name']}"
        for m in matches
        if TEAM in (m["home_team"]["home_team_name"], m["away_team"]["away_team_name"])
    }
    persp = perspective_passes(passes)
    rows: list[dict] = []
    for split_type, split_value, keep, with_tilt in split_specs([m["match_id"] for m in matches]):
        rows.extend(rows_for_spec(split_type, split_value, keep, with_tilt, poss, persp, minutes))
    table = pd.DataFrame(rows)
    table = add_reference(table)
    match_mask = table["split_type"] == "match"
    table.loc[match_mask, "split_value"] = table.loc[match_mask, "split_value"].astype(int).map(labels)
    table = table[~(match_mask & (table["team"] != TEAM))].reset_index(drop=True)
    return table[["split_type", "split_value", "team", "metric", "value", "n", "minutes", "mean_24", "median_24", "rank", "n_teams"]]


def export() -> None:
    poss, passes, minutes = build_tables()
    poss.to_csv(POSSESSIONS_FILE, index=False)
    passes.to_csv(PASSES_FILE, index=False)
    build_summary(poss, passes, minutes).to_csv(SUMMARY_FILE, index=False)


if __name__ == "__main__":
    export()
