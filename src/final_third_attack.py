import json
import math
from collections import defaultdict
from typing import Callable

import numpy as np
import pandas as pd

from build_up import BOX_X, BOX_Y, FINAL_THIRD_X, PROCESSED_DIR, is_counted_location, load_match, match_teams, split_possessions, stage_of
from central_circulation import consistency_table
from download_data import MATCHES_FILE, RAW_DIR, XT_FILE, all_match_ids, england_match_ids
from england_positions import TEAM, surname
from match_timeline import goal_diff_before, goal_events, state_of
from possession_style import (
    EXTRA_TIME_PERIODS,
    GAME_STATES,
    MIN_COMPARE_MINUTES,
    REGULAR_PERIODS,
    RESTART_PASS_TYPES,
    STAGES,
    add_reference,
    controlled_point,
    state_minutes,
    third_of,
)
from possession_style_extras import (
    GOAL_CENTRE,
    LANES,
    NO_POSITION_GROUP,
    lane_name,
    minutes_in_periods,
    modal_group,
    period_bounds,
    player_intervals,
)

SUMMARY_FILE = PROCESSED_DIR / "final_third_attack_summary.csv"
CONSISTENCY_FILE = PROCESSED_DIR / "final_third_attack_consistency.csv"
SHOTS_FILE = PROCESSED_DIR / "final_third_attack_shots.csv"
ENTRIES_FILE = PROCESSED_DIR / "final_third_attack_entries.csv"
CHANCE_PASSES_FILE = PROCESSED_DIR / "final_third_attack_england_chance_passes.csv"
PLAYERS_FILE = PROCESSED_DIR / "final_third_attack_players.csv"
XT_ACTIONS_FILE = PROCESSED_DIR / "final_third_attack_england_xt_actions.csv"
XT_ZONES_FILE = PROCESSED_DIR / "final_third_attack_xt_zones.csv"
SANITY_FILE = PROCESSED_DIR / "final_third_attack_sanity.csv"

SIX_YARD_X = 114.0
SIX_YARD_Y = (30.0, 50.0)
DEEP_X = 102.0
XT_COLUMNS = 12
XT_ROWS = 8
PITCH_LENGTH = 120.0
PITCH_WIDTH = 80.0
PENALTY = "Penalty"
THROUGH_BALL = "Through Ball"
FOOT_PARTS = ("Left Foot", "Right Foot")
HEAD = "Head"
SET_PIECE_PATTERNS = ("From Corner", "From Free Kick")
SHOT_PATTERNS = {
    "Regular Play": "regular_play",
    "From Counter": "from_counter",
    "From Corner": "from_corner",
    "From Free Kick": "from_free_kick",
    "From Throw In": "from_throw_in",
}
OTHER_PATTERN = "other_pattern"
ASSIST_TYPES = ("cut_back", "cross", "through_ball", "ground_pass", "low_pass", "high_pass", "none")
HEIGHT_ASSIST = {"Ground Pass": "ground_pass", "Low Pass": "low_pass", "High Pass": "high_pass"}
ENTRY_METHODS = ("pass", "carry", "dribble")
SCOPES = ("open_play", "all")
DEPTHS = ("early", "deep")
PASS_TYPES = (("cross", "cross"), ("cutback", "cut_back"), ("through_ball", "through_ball"))
THIRDS = ("own", "middle", "final")
CHAIN_TYPES = ("Pass", "Carry", "Dribble", "Shot", "Ball Receipt*", "Miscontrol", "Dispossessed", "Ball Recovery", "Foul Won")
PLAYER_METRICS = ("key_passes", "xa", "xgchain", "xgbuildup", "xt_total", "xt_pass", "xt_carry")
KEY_COLUMNS = ["match_id", "team", "period", "possession"]
STAGE_NAMES = STAGES
Key = tuple[str, int, int]
Point = tuple[float, float]


def load_xt_grid() -> np.ndarray:
    grid = np.array(json.loads(XT_FILE.read_text(encoding="utf-8")), dtype=float)
    assert grid.shape == (XT_ROWS, XT_COLUMNS)
    return grid


XT_GRID = load_xt_grid()


def xt_cell(x: float, y: float) -> tuple[int, int]:
    column = min(max(int(x / PITCH_LENGTH * XT_COLUMNS), 0), XT_COLUMNS - 1)
    row = min(max(int(y / PITCH_WIDTH * XT_ROWS), 0), XT_ROWS - 1)
    return column, row


def xt_value(x: float, y: float) -> float:
    column, row = xt_cell(x, y)
    return float(XT_GRID[row, column])


def in_box(point: Point | list[float]) -> bool:
    return point[0] >= BOX_X and BOX_Y[0] <= point[1] <= BOX_Y[1]


def in_six_yard(x: float, y: float) -> bool:
    return x >= SIX_YARD_X and SIX_YARD_Y[0] <= y <= SIX_YARD_Y[1]


def depth_of(x: float) -> str:
    return DEPTHS[1] if x >= DEEP_X else DEPTHS[0]


def is_penalty(shot_event: dict) -> bool:
    return shot_event["shot"]["type"]["name"] == PENALTY


def pass_type_name(details: dict) -> str | None:
    return details.get("type", {}).get("name")


def is_through_ball(details: dict) -> bool:
    return details.get("technique", {}).get("name") == THROUGH_BALL or bool(details.get("through_ball", False))


def assist_type_of(details: dict) -> str:
    if details.get("cut_back"):
        return "cut_back"
    if details.get("cross"):
        return "cross"
    if is_through_ball(details):
        return "through_ball"
    return HEIGHT_ASSIST[details["height"]["name"]]


def pattern_of(play_pattern: str) -> str:
    return SHOT_PATTERNS.get(play_pattern, OTHER_PATTERN)


def shot_row(match_id: int, event: dict, stage: str, opponent: str, goals: list[dict], by_id: dict[str, dict]) -> dict:
    details = event["shot"]
    x, y = event["location"][:2]
    key_pass_id = details.get("key_pass_id")
    key_pass = by_id.get(key_pass_id) if key_pass_id else None
    key_details = key_pass["pass"] if key_pass is not None else None
    return {
        "match_id": match_id,
        "team": event["team"]["name"],
        "opponent": opponent,
        "stage": stage,
        "period": event["period"],
        "extra_time": event["period"] in EXTRA_TIME_PERIODS,
        "possession": event["possession"],
        "index": event["index"],
        "game_state": state_of(goal_diff_before(goals, event["index"])),
        "player": event["player"]["name"],
        "position": event.get("position", {}).get("name"),
        "x": x,
        "y": y,
        "xg": details.get("statsbomb_xg", 0.0),
        "distance": math.hypot(GOAL_CENTRE[0] - x, GOAL_CENTRE[1] - y),
        "inside_box": in_box((x, y)),
        "inside_six_yard": in_six_yard(x, y),
        "body_part": details["body_part"]["name"],
        "head": details["body_part"]["name"] == HEAD,
        "foot": details["body_part"]["name"] in FOOT_PARTS,
        "first_time": bool(details.get("first_time", False)),
        "one_on_one": bool(details.get("one_on_one", False)),
        "shot_type": details["type"]["name"],
        "penalty": details["type"]["name"] == PENALTY,
        "outcome": details["outcome"]["name"],
        "goal": details["outcome"]["name"] == "Goal",
        "play_pattern": event["play_pattern"]["name"],
        "pattern": pattern_of(event["play_pattern"]["name"]),
        "set_piece": event["play_pattern"]["name"] in SET_PIECE_PATTERNS,
        "key_pass_id": key_pass_id,
        "assist_type": assist_type_of(key_details) if key_details is not None else "none",
        "assist_restart": key_details is not None and pass_type_name(key_details) in RESTART_PASS_TYPES,
        "assister": key_pass["player"]["name"] if key_pass is not None else None,
        "end_x": details["end_location"][0],
        "end_y": details["end_location"][1],
    }


def pass_row(
    match_id: int,
    event: dict,
    stage: str,
    opponent: str,
    goals: list[dict],
    key_shots: dict[str, dict],
    np_shots: dict[Key, list[tuple[int, float]]],
) -> dict:
    details = event["pass"]
    start, end = event["location"][:2], details["end_location"][:2]
    shot = key_shots.get(event["id"])
    key = (event["team"]["name"], event["period"], event["possession"])
    xa = shot["shot"].get("statsbomb_xg", 0.0) if shot is not None and not is_penalty(shot) else 0.0
    return {
        "match_id": match_id,
        "team": event["team"]["name"],
        "opponent": opponent,
        "stage": stage,
        "period": event["period"],
        "extra_time": event["period"] in EXTRA_TIME_PERIODS,
        "possession": event["possession"],
        "index": event["index"],
        "pass_id": event["id"],
        "game_state": state_of(goal_diff_before(goals, event["index"])),
        "player": event["player"]["name"],
        "position": event.get("position", {}).get("name"),
        "recipient": details.get("recipient", {}).get("name"),
        "x": start[0],
        "y": start[1],
        "end_x": end[0],
        "end_y": end[1],
        "origin_lane": lane_name(start[1]),
        "origin_depth": depth_of(start[0]),
        "in_final_third_start": start[0] >= FINAL_THIRD_X,
        "end_in_box": in_box(end),
        "completed": "outcome" not in details,
        "pass_type": pass_type_name(details) or "regular",
        "restart": pass_type_name(details) in RESTART_PASS_TYPES,
        "height": details["height"]["name"],
        "cross": bool(details.get("cross", False)),
        "cut_back": bool(details.get("cut_back", False)),
        "through_ball_technique": details.get("technique", {}).get("name") == THROUGH_BALL,
        "through_ball_flag": bool(details.get("through_ball", False)),
        "through_ball": is_through_ball(details),
        "shot_assist_flag": bool(details.get("shot_assist", False)),
        "goal_assist_flag": bool(details.get("goal_assist", False)),
        "key_pass": shot is not None,
        "xa": xa,
        "shot_after": any(i > event["index"] for i, _ in np_shots.get(key, ())),
    }


def np_shot_index(events: list[dict]) -> dict[Key, list[tuple[int, float]]]:
    shots: dict[Key, list[tuple[int, float]]] = defaultdict(list)
    for event in events:
        if event["type"]["name"] == "Shot" and not is_penalty(event):
            shots[(event["team"]["name"], event["period"], event["possession"])].append(
                (event["index"], event["shot"].get("statsbomb_xg", 0.0))
            )
    return shots


def entry_rows(
    match_id: int,
    events: list[dict],
    stage: str,
    sides: dict[str, tuple[str, list[dict]]],
    np_shots: dict[Key, list[tuple[int, float]]],
) -> list[dict]:
    last_point: dict[Key, Point] = {}
    rows = []
    for event in events:
        team = event["team"]["name"]
        if team != event["possession_team"]["name"]:
            continue
        key = (team, event["period"], event["possession"])
        kind = event["type"]["name"]
        method = start = end = None
        if kind == "Pass" and "outcome" not in event["pass"] and pass_type_name(event["pass"]) not in RESTART_PASS_TYPES:
            method, start, end = ENTRY_METHODS[0], event["location"][:2], event["pass"]["end_location"][:2]
        elif kind == "Carry":
            method, start, end = ENTRY_METHODS[1], event["location"][:2], event["carry"]["end_location"][:2]
        elif kind == "Dribble" and event["dribble"]["outcome"]["name"] == "Complete":
            method, start, end = ENTRY_METHODS[2], last_point.get(key), event["location"][:2]
        if method is not None and start is not None and not in_box(start) and in_box(end):
            after = [xg for i, xg in np_shots.get(key, ()) if i > event["index"]]
            opponent, goals = sides[team]
            rows.append(
                {
                    "match_id": match_id,
                    "team": team,
                    "opponent": opponent,
                    "stage": stage,
                    "period": event["period"],
                    "extra_time": event["period"] in EXTRA_TIME_PERIODS,
                    "possession": event["possession"],
                    "index": event["index"],
                    "game_state": state_of(goal_diff_before(goals, event["index"])),
                    "method": method,
                    "player": event["player"]["name"],
                    "position": event.get("position", {}).get("name"),
                    "x": start[0],
                    "y": start[1],
                    "end_x": end[0],
                    "end_y": end[1],
                    "origin_lane": lane_name(start[1]),
                    "end_lane": lane_name(end[1]),
                    "shot_after": bool(after),
                    "np_xg_after": float(sum(after)),
                }
            )
        point = controlled_point(event)
        if point is not None:
            last_point[key] = point
    return rows


def xt_rows(match_id: int, events: list[dict], stage: str, sides: dict[str, tuple[str, list[dict]]]) -> list[dict]:
    rows = []
    for event in events:
        kind = event["type"]["name"]
        if kind not in ("Pass", "Carry") or "location" not in event:
            continue
        details = event["pass"] if kind == "Pass" else event["carry"]
        if kind == "Pass" and ("outcome" in details or pass_type_name(details) in RESTART_PASS_TYPES):
            continue
        start, end = event["location"][:2], details["end_location"][:2]
        team = event["team"]["name"]
        opponent, goals = sides[team]
        start_value, end_value = xt_value(*start), xt_value(*end)
        rows.append(
            {
                "match_id": match_id,
                "team": team,
                "opponent": opponent,
                "stage": stage,
                "period": event["period"],
                "extra_time": event["period"] in EXTRA_TIME_PERIODS,
                "possession": event["possession"],
                "index": event["index"],
                "game_state": state_of(goal_diff_before(goals, event["index"])),
                "kind": kind.lower(),
                "player": event["player"]["name"],
                "position": event.get("position", {}).get("name"),
                "x": start[0],
                "y": start[1],
                "end_x": end[0],
                "end_y": end[1],
                "origin_third": third_of(start[0]),
                "origin_lane": lane_name(start[1]),
                "xt_start": start_value,
                "xt_end": end_value,
                "xt_added": end_value - start_value,
            }
        )
    return rows


def possession_rows(match_id: int, events: list[dict], stage: str, sides: dict[str, tuple[str, list[dict]]]) -> list[dict]:
    rows = []
    for _, chain in split_possessions(events):
        for period in sorted({e["period"] for e in chain}):
            part = [e for e in chain if e["period"] == period]
            owner = part[0]["possession_team"]["name"]
            if not any(e["team"]["name"] == owner and is_counted_location(e) for e in part):
                continue
            opponent, goals = sides[owner]
            rows.append(
                {
                    "match_id": match_id,
                    "team": owner,
                    "opponent": opponent,
                    "stage": stage,
                    "period": period,
                    "possession": part[0]["possession"],
                    "extra_time": period in EXTRA_TIME_PERIODS,
                    "game_state": state_of(goal_diff_before(goals, part[0]["index"])),
                    "play_pattern": part[0]["play_pattern"]["name"],
                }
            )
    return rows


def is_chain_action(event: dict, team: str) -> bool:
    if event["team"]["name"] != team or event["type"]["name"] not in CHAIN_TYPES or "player" not in event:
        return False
    kind = event["type"]["name"]
    if kind == "Ball Receipt*":
        return "outcome" not in event.get("ball_receipt", {})
    if kind == "Ball Recovery":
        return not event.get("ball_recovery", {}).get("recovery_failure", False)
    return True


def chain_rows(match_id: int, events: list[dict]) -> list[dict]:
    grouped: dict[Key, list[dict]] = defaultdict(list)
    for event in events:
        if event["type"]["name"] in CHAIN_TYPES and "player" in event:
            grouped[(event["team"]["name"], event["period"], event["possession"])].append(event)
    rows = []
    for (team, period, possession), group in grouped.items():
        shots = [e for e in group if e["type"]["name"] == "Shot"]
        np_xg = sum(e["shot"].get("statsbomb_xg", 0.0) for e in shots if not is_penalty(e))
        if not any(not is_penalty(e) for e in shots):
            continue
        key_pass_ids = {e["shot"]["key_pass_id"] for e in shots if "key_pass_id" in e["shot"]}
        actions = [e for e in group if is_chain_action(e, team)]
        involved = {e["player"]["name"] for e in actions}
        buildup = {
            e["player"]["name"]
            for e in actions
            if e["type"]["name"] != "Shot"
            and e["id"] not in key_pass_ids
            and not (e["type"]["name"] == "Ball Receipt*" and key_pass_ids & set(e.get("related_events", ())))
        }
        positions = {e["player"]["name"]: e.get("position", {}).get("name") for e in actions}
        for player in involved:
            rows.append(
                {
                    "match_id": match_id,
                    "team": team,
                    "period": period,
                    "possession": possession,
                    "player": player,
                    "position": positions[player],
                    "chain_xg": np_xg,
                    "buildup_xg": np_xg if player in buildup else 0.0,
                    "in_buildup": player in buildup,
                }
            )
    return rows


def build_tables() -> dict[str, pd.DataFrame]:
    teams = match_teams()
    stages = stage_of()
    collected: dict[str, list[dict]] = {
        name: [] for name in ("possessions", "shots", "passes", "entries", "xt", "chains", "minutes", "player_minutes")
    }
    for match_id in all_match_ids():
        events = load_match(match_id)
        by_id = {e["id"]: e for e in events}
        stage = stages[match_id]
        sides = {team: (opponent, goal_events(events, team)) for team, opponent in zip(teams[match_id], reversed(teams[match_id]))}
        shot_events = [e for e in events if e["type"]["name"] == "Shot"]
        key_shots = {e["shot"]["key_pass_id"]: e for e in shot_events if "key_pass_id" in e["shot"]}
        np_shots = np_shot_index(events)
        for event in shot_events:
            opponent, goals = sides[event["team"]["name"]]
            collected["shots"].append(shot_row(match_id, event, stage, opponent, goals, by_id))
        for event in events:
            if event["type"]["name"] == "Pass" and "location" in event:
                opponent, goals = sides[event["team"]["name"]]
                collected["passes"].append(pass_row(match_id, event, stage, opponent, goals, key_shots, np_shots))
        collected["possessions"].extend(possession_rows(match_id, events, stage, sides))
        collected["entries"].extend(entry_rows(match_id, events, stage, sides, np_shots))
        collected["xt"].extend(xt_rows(match_id, events, stage, sides))
        collected["chains"].extend(chain_rows(match_id, events))
        for team, (_, goals) in sides.items():
            for row in state_minutes(events, goals):
                collected["minutes"].append({"match_id": match_id, "team": team, "stage": stage, **row})
        bounds = period_bounds(events)
        for (team, player), interval in player_intervals(events).items():
            collected["player_minutes"].append(
                {
                    "match_id": match_id,
                    "team": team,
                    "player": player,
                    "minutes": minutes_in_periods(interval, bounds, REGULAR_PERIODS),
                }
            )
    tables = {name: pd.DataFrame(rows) for name, rows in collected.items()}
    tables["possessions"] = attach_possession_columns(tables["possessions"], tables["shots"], tables["entries"], tables["xt"])
    return tables


def attach_possession_columns(
    possessions: pd.DataFrame, shots: pd.DataFrame, entries: pd.DataFrame, xt: pd.DataFrame
) -> pd.DataFrame:
    frame = possessions.copy()
    np_shots = shots[~shots["penalty"]]
    shot_sums = np_shots.groupby(KEY_COLUMNS).agg(np_shots=("xg", "size"), np_xg=("xg", "sum")).reset_index()
    frame = frame.merge(shot_sums, on=KEY_COLUMNS, how="left")
    frame[["np_shots", "np_xg"]] = frame[["np_shots", "np_xg"]].fillna(0)
    frame["has_np_shot"] = frame["np_shots"] > 0
    ordered = entries.sort_values("index")
    first = ordered.groupby(KEY_COLUMNS).first().reset_index()
    first = first[KEY_COLUMNS + ["method", "origin_lane", "shot_after", "np_xg_after"]].rename(
        columns={
            "method": "first_entry_method",
            "origin_lane": "first_entry_lane",
            "shot_after": "entry_shot_after",
            "np_xg_after": "entry_np_xg_after",
        }
    )
    frame = frame.merge(first, on=KEY_COLUMNS, how="left")
    frame["has_entry"] = frame["first_entry_method"].notna()
    for method in ENTRY_METHODS:
        keys = entries.loc[entries["method"] == method, KEY_COLUMNS].drop_duplicates().assign(**{f"has_entry_{method}": True})
        frame = frame.merge(keys, on=KEY_COLUMNS, how="left")
        frame[f"has_entry_{method}"] = frame[f"has_entry_{method}"].fillna(False).astype(bool)
    frame[["entry_shot_after"]] = frame[["entry_shot_after"]].fillna(False).astype(bool)
    frame["entry_np_xg_after"] = frame["entry_np_xg_after"].fillna(0.0)
    sums = xt.pivot_table(index=KEY_COLUMNS, columns="kind", values="xt_added", aggfunc="sum", fill_value=0.0).reset_index()
    sums.columns = [c if c in KEY_COLUMNS else f"xt_{c}" for c in sums.columns]
    frame = frame.merge(sums, on=KEY_COLUMNS, how="left")
    frame[["xt_pass", "xt_carry"]] = frame[["xt_pass", "xt_carry"]].fillna(0.0)
    frame["xt_total"] = frame["xt_pass"] + frame["xt_carry"]
    return frame


def put(out: dict[str, tuple[float, int]], name: str, values: pd.Series) -> None:
    if len(values):
        out[name] = (float(values.mean()), len(values))


def put_value(out: dict[str, tuple[float, int]], name: str, value: float, n: int) -> None:
    if n > 0 and not np.isnan(value):
        out[name] = (float(value), n)


def pass_type_metrics(out: dict[str, tuple[float, int]], base: pd.DataFrame, scope: str) -> None:
    for name, column in PASS_TYPES:
        cell = base[base[column]]
        put(out, f"{name}_share_final_third_{scope}", base[column])
        put(out, f"{name}_completion_{scope}", cell["completed"])
        put(out, f"{name}_followed_by_shot_{scope}", cell["shot_after"])
        put(out, f"{name}_key_pass_share_{scope}", cell["key_pass"])
        put(out, f"{name}_xa_per_{name}_{scope}", cell["xa"])
        put(out, f"{name}_end_in_box_share_{scope}", cell["end_in_box"])
        for lane in LANES:
            put(out, f"{name}_origin_lane_share_{lane}_{scope}", cell["origin_lane"] == lane)
        for depth in DEPTHS:
            put(out, f"{name}_origin_depth_share_{depth}_{scope}", cell["origin_depth"] == depth)


def box_entry_metrics(out: dict[str, tuple[float, int]], poss: pd.DataFrame, entries: pd.DataFrame) -> None:
    put(out, "box_entry_possession_share", poss["has_entry"])
    for method in ENTRY_METHODS:
        put(out, f"box_entry_possession_share_{method}", poss[f"has_entry_{method}"])
        put(out, f"entry_method_share_{method}", entries["method"] == method)
    for lane in LANES:
        put(out, f"entry_origin_lane_share_{lane}", entries["origin_lane"] == lane)
    entry_poss = poss[poss["has_entry"]]
    put(out, "entry_possession_shot_share", entry_poss["entry_shot_after"])
    put(out, "entry_possession_np_xg", entry_poss["entry_np_xg_after"])
    for method in ENTRY_METHODS:
        cell = entry_poss[entry_poss["first_entry_method"] == method]
        put(out, f"entry_possession_shot_share_method_{method}", cell["entry_shot_after"])
        put(out, f"entry_possession_np_xg_method_{method}", cell["entry_np_xg_after"])
    for lane in LANES:
        cell = entry_poss[entry_poss["first_entry_lane"] == lane]
        put(out, f"entry_possession_shot_share_lane_{lane}", cell["entry_shot_after"])
        put(out, f"entry_possession_np_xg_lane_{lane}", cell["entry_np_xg_after"])


def shot_metrics(out: dict[str, tuple[float, int]], poss: pd.DataFrame, shots: pd.DataFrame) -> None:
    n_poss = len(poss)
    if n_poss:
        put_value(out, "np_shots_per_possession", len(shots) / n_poss, n_poss)
        put_value(out, "np_xg_per_possession", shots["xg"].sum() / n_poss, n_poss)
        put(out, "np_shot_possession_share", poss["has_np_shot"])
    put(out, "np_xg_per_shot", shots["xg"])
    put(out, "mean_shot_distance", shots["distance"])
    put(out, "share_shots_inside_box", shots["inside_box"])
    put(out, "share_shots_inside_six_yard", shots["inside_six_yard"])
    put(out, "share_shots_head", shots["head"])
    put(out, "share_shots_foot", shots["foot"])
    put(out, "share_shots_first_time", shots["first_time"])
    put(out, "share_shots_one_on_one", shots["one_on_one"])
    put(out, "share_shots_set_piece", shots["set_piece"])
    put(out, "share_shots_open_play", ~shots["set_piece"])
    for pattern in (*SHOT_PATTERNS.values(), OTHER_PATTERN):
        put(out, f"share_shots_pattern_{pattern}", shots["pattern"] == pattern)
    for assist in ASSIST_TYPES:
        put(out, f"shot_assist_share_{assist}", shots["assist_type"] == assist)


def xt_metrics(out: dict[str, tuple[float, int]], poss: pd.DataFrame, xt: pd.DataFrame) -> None:
    n_poss = len(poss)
    if n_poss:
        put_value(out, "xt_per_possession", poss["xt_total"].mean(), n_poss)
        put_value(out, "xt_pass_per_possession", poss["xt_pass"].mean(), n_poss)
        put_value(out, "xt_carry_per_possession", poss["xt_carry"].mean(), n_poss)
    total = xt["xt_added"].sum()
    if total > 0:
        put_value(out, "xt_pass_share", xt.loc[xt["kind"] == "pass", "xt_added"].sum() / total, len(xt))
        put_value(out, "xt_carry_share", xt.loc[xt["kind"] == "carry", "xt_added"].sum() / total, len(xt))
        for third in THIRDS:
            put_value(out, f"xt_share_origin_third_{third}", xt.loc[xt["origin_third"] == third, "xt_added"].sum() / total, len(xt))
        for lane in LANES:
            put_value(out, f"xt_share_origin_lane_{lane}", xt.loc[xt["origin_lane"] == lane, "xt_added"].sum() / total, len(xt))


def team_metrics(poss: pd.DataFrame, shots: pd.DataFrame, entries: pd.DataFrame, passes: pd.DataFrame, xt: pd.DataFrame, minutes: float) -> dict[str, tuple[float, int]]:
    out: dict[str, tuple[float, int]] = {}
    np_shots = shots[~shots["penalty"]]
    box_entry_metrics(out, poss, entries)
    shot_metrics(out, poss, np_shots)
    xt_metrics(out, poss, xt)
    final_third = passes[passes["in_final_third_start"]]
    for scope in SCOPES:
        base = final_third if scope == "all" else final_third[~final_third["restart"]]
        pass_type_metrics(out, base, scope)
    through = passes[passes["through_ball_technique"] | passes["through_ball_flag"]]
    through_cell = passes[passes["through_ball"]]
    put(out, "through_ball_share_all_passes", passes["through_ball"])
    put(out, "through_ball_completion_any_origin", through_cell["completed"])
    put(out, "through_ball_followed_by_shot_any_origin", through_cell["shot_after"])
    put(out, "through_ball_key_pass_share_any_origin", through_cell["key_pass"])
    put(out, "through_ball_xa_per_through_ball_any_origin", through_cell["xa"])
    put(out, "through_ball_origin_final_third_share", through_cell["in_final_third_start"])
    put_value(out, "through_ball_count_technique", float(passes["through_ball_technique"].sum()), int(passes["through_ball_technique"].sum()))
    put_value(out, "through_ball_count_flag", float(passes["through_ball_flag"].sum()), int(passes["through_ball_flag"].sum()))
    put_value(out, "through_ball_count_any", float(len(through)), len(through))
    if minutes and minutes > 0:
        for name, total, n in (
            ("box_entries_per_90", len(entries), len(entries)),
            ("np_shots_per_90", len(np_shots), len(np_shots)),
            ("np_xg_per_90", np_shots["xg"].sum(), len(np_shots)),
            ("crosses_per_90", int(final_third["cross"].sum()), int(final_third["cross"].sum())),
            ("xt_per_90", xt["xt_added"].sum(), len(xt)),
        ):
            put_value(out, name, total / minutes * 90, n)
    return out


def split_specs(match_ids: list[int]) -> list[tuple[str, str, Callable]]:
    regular = lambda d: d["period"].isin(REGULAR_PERIODS)
    specs: list[tuple[str, str, Callable]] = [
        ("all", "regular_time", regular),
        ("all", "extra_time", lambda d: d["period"].isin(EXTRA_TIME_PERIODS)),
    ]
    for state in GAME_STATES:
        specs.append(("game_state", state, lambda d, s=state: regular(d) & (d["game_state"] == s)))
    for stage in STAGE_NAMES:
        specs.append(("stage", stage, lambda d, s=stage: regular(d) & (d["stage"] == s)))
    for match_id in match_ids:
        specs.append(("match", str(match_id), lambda d, m=match_id: regular(d) & (d["match_id"] == m)))
    return specs


def rows_for_spec(split_type: str, split_value: str, keep: Callable, tables: dict[str, pd.DataFrame]) -> list[dict]:
    sliced = {name: tables[name][keep(tables[name])] for name in ("possessions", "shots", "passes", "entries", "xt", "minutes")}
    grouped = {name: dict(list(frame.groupby("team"))) for name, frame in sliced.items()}
    minutes_by_team = sliced["minutes"].groupby("team")["minutes"].sum()
    rows = []
    for team, poss in grouped["possessions"].items():
        empty = lambda name: sliced[name].iloc[0:0]
        minutes_value = float(minutes_by_team.get(team, np.nan))
        metrics = team_metrics(
            poss,
            grouped["shots"].get(team, empty("shots")),
            grouped["entries"].get(team, empty("entries")),
            grouped["passes"].get(team, empty("passes")),
            grouped["xt"].get(team, empty("xt")),
            minutes_value,
        )
        for metric, (value, n) in metrics.items():
            rows.append(
                {
                    "split_type": split_type,
                    "split_value": split_value,
                    "team": team,
                    "metric": metric,
                    "value": value,
                    "n": n,
                    "minutes": minutes_value,
                }
            )
    return rows


def england_match_labels() -> dict[int, str]:
    matches = json.loads(MATCHES_FILE.read_text(encoding="utf-8"))
    return {
        m["match_id"]: f"{m['match_date']} {m['away_team']['away_team_name'] if m['home_team']['home_team_name'] == TEAM else m['home_team']['home_team_name']}"
        for m in matches
        if TEAM in (m["home_team"]["home_team_name"], m["away_team"]["away_team_name"])
    }


def build_summary(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    labels = england_match_labels()
    matches = json.loads(MATCHES_FILE.read_text(encoding="utf-8"))
    rows: list[dict] = []
    for split_type, split_value, keep in split_specs([m["match_id"] for m in matches]):
        rows.extend(rows_for_spec(split_type, split_value, keep, tables))
    table = add_reference(pd.DataFrame(rows))
    match_mask = table["split_type"] == "match"
    table.loc[match_mask, "split_value"] = table.loc[match_mask, "split_value"].astype(int).map(labels)
    table = table[~(match_mask & (table["team"] != TEAM))].reset_index(drop=True)
    return table[["split_type", "split_value", "team", "metric", "value", "n", "minutes", "mean_24", "median_24", "rank", "n_teams"]]


def player_table(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    regular_passes = tables["passes"][tables["passes"]["period"].isin(REGULAR_PERIODS)]
    regular_xt = tables["xt"][tables["xt"]["period"].isin(REGULAR_PERIODS)]
    chains = tables["chains"][tables["chains"]["period"].isin(REGULAR_PERIODS)]
    shots = tables["shots"][tables["shots"]["period"].isin(REGULAR_PERIODS) & ~tables["shots"]["penalty"]]
    keys = ["team", "player"]
    key_passes = regular_passes[regular_passes["key_pass"]]
    frame = pd.DataFrame(
        {
            "key_passes": key_passes.groupby(keys).size(),
            "key_passes_open_play": key_passes[~key_passes["restart"]].groupby(keys).size(),
            "goal_assists": key_passes[key_passes["goal_assist_flag"]].groupby(keys).size(),
            "xa": key_passes.groupby(keys)["xa"].sum(),
            "xa_open_play": key_passes[~key_passes["restart"]].groupby(keys)["xa"].sum(),
            "xgchain": chains.groupby(keys)["chain_xg"].sum(),
            "xgbuildup": chains.groupby(keys)["buildup_xg"].sum(),
            "xgchain_possessions": chains.groupby(keys).size(),
            "xt_pass": regular_xt[regular_xt["kind"] == "pass"].groupby(keys)["xt_added"].sum(),
            "xt_carry": regular_xt[regular_xt["kind"] == "carry"].groupby(keys)["xt_added"].sum(),
        }
    )
    minutes = tables["player_minutes"].groupby(keys)["minutes"].sum()
    matches_played = tables["player_minutes"][tables["player_minutes"]["minutes"] > 0].groupby(keys)["match_id"].nunique()
    group_of = regular_passes.groupby(keys)["position"].apply(modal_group)
    frame = pd.DataFrame({"minutes": minutes}).join(frame, how="left").join(matches_played.rename("matches_played"))
    frame = frame.fillna(0.0)
    frame["xt_total"] = frame["xt_pass"] + frame["xt_carry"]
    frame["position_group"] = group_of.reindex(frame.index).fillna(NO_POSITION_GROUP)
    team_np_xg = shots.groupby("team")["xg"].sum()
    totals = frame.groupby("team")[["key_passes", "xa", "xt_total", "xt_pass", "xt_carry"]].transform("sum")
    for metric in PLAYER_METRICS:
        if metric in ("xgchain", "xgbuildup"):
            denominator = frame.index.get_level_values("team").map(team_np_xg).to_numpy()
        else:
            denominator = totals[metric]
        frame[f"{metric}_share_of_team"] = frame[metric] / denominator
        frame[f"{metric}_per_90"] = frame[metric] / frame["minutes"].where(frame["minutes"] > 0) * 90
    return frame.reset_index()


def england_players(players: pd.DataFrame) -> pd.DataFrame:
    pool = players[(players["minutes"] >= MIN_COMPARE_MINUTES) & (players["position_group"] != NO_POSITION_GROUP)]
    england = players[(players["team"] == TEAM) & (players["minutes"] >= MIN_COMPARE_MINUTES)].copy()
    england["n_group"] = england["position_group"].map(pool.groupby("position_group").size())
    metrics = [f"{m}{suffix}" for m in PLAYER_METRICS for suffix in ("_share_of_team", "_per_90")]
    for metric in metrics:
        peers = pool.groupby("position_group")[metric]
        england[f"{metric}_group_mean"] = england["position_group"].map(peers.mean())
        england[f"{metric}_group_median"] = england["position_group"].map(peers.median())
        england[f"{metric}_group_rank"] = [
            int((pool.loc[pool["position_group"] == row.position_group, metric] > getattr(row, metric)).sum()) + 1
            for row in england.itertuples()
        ]
    england["display_name"] = england["player"].map(surname)
    first = ["team", "player", "display_name", "position_group", "minutes", "n_group", "matches_played"]
    england = england.sort_values("xgchain", ascending=False)
    return england[first + [c for c in england.columns if c not in first]].reset_index(drop=True)


def xt_zone_table(xt: pd.DataFrame) -> pd.DataFrame:
    regular = xt[xt["period"].isin(REGULAR_PERIODS)].copy()
    cells = np.array([xt_cell(x, y) for x, y in zip(regular["x"], regular["y"])])
    regular["cell_x"], regular["cell_y"] = cells[:, 0], cells[:, 1]
    grouped = regular.groupby(["team", "cell_x", "cell_y"]).agg(n_actions=("xt_added", "size"), xt_added=("xt_added", "sum")).reset_index()
    grouped["share_of_team_xt"] = grouped["xt_added"] / grouped.groupby("team")["xt_added"].transform("sum")
    grouped["cell_x_centre"] = (grouped["cell_x"] + 0.5) * PITCH_LENGTH / XT_COLUMNS
    grouped["cell_y_centre"] = (grouped["cell_y"] + 0.5) * PITCH_WIDTH / XT_ROWS
    grouped["grid_value"] = [float(XT_GRID[row, column]) for column, row in zip(grouped["cell_x"], grouped["cell_y"])]
    return grouped


def england_chance_passes(passes: pd.DataFrame) -> pd.DataFrame:
    england = passes[(passes["team"] == TEAM) & (passes["cross"] | passes["cut_back"] | passes["through_ball"] | passes["key_pass"])]
    return england.assign(display_name=england["player"].map(surname)).reset_index(drop=True)


def raw_shot_counts() -> pd.DataFrame:
    rows = []
    for match_id in all_match_ids():
        for event in json.loads((RAW_DIR / "events" / f"{match_id}.json").read_text(encoding="utf-8")):
            if event["type"]["name"] == "Shot":
                rows.append(
                    {
                        "team": event["team"]["name"],
                        "period": event["period"],
                        "penalty": event["shot"]["type"]["name"] == PENALTY,
                        "xg": event["shot"].get("statsbomb_xg", 0.0),
                    }
                )
    return pd.DataFrame(rows)


def independent_chain_totals(player: str, team: str = TEAM) -> tuple[float, float]:
    chain_total = 0.0
    buildup_total = 0.0
    for match_id in england_match_ids():
        by_possession: dict[tuple[int, int], list[dict]] = defaultdict(list)
        for e in json.loads((RAW_DIR / "events" / f"{match_id}.json").read_text(encoding="utf-8")):
            if e["period"] in REGULAR_PERIODS and e["team"]["name"] == team:
                by_possession[(e["period"], e["possession"])].append(e)
        for mine in by_possession.values():
            shots = [e for e in mine if kind_of(e) == "Shot"]
            np_shots = [e for e in shots if e["shot"]["type"]["name"] != PENALTY]
            if not np_shots:
                continue
            np_xg = sum(e["shot"]["statsbomb_xg"] for e in np_shots)
            key_ids = {e["shot"]["key_pass_id"] for e in shots if "key_pass_id" in e["shot"]}
            touches = [
                e
                for e in mine
                if kind_of(e) in CHAIN_TYPES
                and "player" in e
                and e["player"]["name"] == player
                and not (kind_of(e) == "Ball Receipt*" and "outcome" in e.get("ball_receipt", {}))
                and not (kind_of(e) == "Ball Recovery" and e.get("ball_recovery", {}).get("recovery_failure"))
            ]
            if touches:
                chain_total += np_xg
            early = [
                e
                for e in touches
                if kind_of(e) != "Shot" and e["id"] not in key_ids and not (kind_of(e) == "Ball Receipt*" and key_ids & set(e.get("related_events", [])))
            ]
            if early:
                buildup_total += np_xg
    return chain_total, buildup_total


def kind_of(event: dict) -> str:
    return event["type"]["name"]


def sanity_checks(tables: dict[str, pd.DataFrame], players: pd.DataFrame) -> pd.DataFrame:
    raw = raw_shot_counts()
    mine = tables["shots"]
    mine_period = mine[mine["period"] <= 4]
    raw_counts = raw[raw["period"] <= 4].groupby("team").size()
    mine_counts = mine_period.groupby("team").size()
    england_raw_np = raw[(raw["team"] == TEAM) & (raw["period"] <= 4) & ~raw["penalty"]]["xg"].sum()
    england_mine_np = mine_period[(mine_period["team"] == TEAM) & ~mine_period["penalty"]]["xg"].sum()
    possession_file = PROCESSED_DIR / "possession_style_possessions.csv"
    reference = pd.read_csv(possession_file).groupby("team").size()
    mine_possessions = tables["possessions"].groupby("team").size()
    chain_player = "Declan Rice"
    chain_independent = independent_chain_totals(chain_player)
    chain_table = players[(players["team"] == TEAM) & (players["player"] == chain_player)][["xgchain", "xgbuildup"]].iloc[0]
    key_by_flag = int((tables["passes"]["shot_assist_flag"] | tables["passes"]["goal_assist_flag"]).sum())
    key_by_link = int(tables["passes"]["key_pass"].sum())
    rows = [
        ("shots_per_team_match_raw_periods_1_4", bool((raw_counts.sort_index() == mine_counts.sort_index()).all())),
        ("shots_total_raw_periods_1_4", int(raw_counts.sum())),
        ("shots_total_table_periods_1_4", int(mine_counts.sum())),
        ("england_shots_raw_periods_1_4", int(raw_counts[TEAM])),
        ("england_shots_raw_incl_shootout", int((raw["team"] == TEAM).sum())),
        ("england_np_xg_raw_periods_1_4", float(england_raw_np)),
        ("england_np_xg_table_periods_1_4", float(england_mine_np)),
        ("np_xg_match", bool(abs(england_raw_np - england_mine_np) < 1e-9)),
        ("possessions_equal_possession_style_all_teams", bool((reference.sort_index() == mine_possessions.sort_index()).all())),
        ("key_passes_by_flag_all_teams", key_by_flag),
        ("key_passes_by_shot_link_all_teams", key_by_link),
        ("through_ball_technique_count_all_passes", int(tables["passes"]["through_ball_technique"].sum())),
        ("through_ball_flag_count_all_passes", int(tables["passes"]["through_ball_flag"].sum())),
        ("shots_by_non_owner_team_possession", int(len(tables["shots"]) - len(tables["shots"].merge(tables["possessions"][KEY_COLUMNS], on=KEY_COLUMNS)))),
        (f"xgchain_independent_{chain_player}", chain_independent[0]),
        (f"xgchain_table_{chain_player}", float(chain_table["xgchain"])),
        (f"xgbuildup_independent_{chain_player}", chain_independent[1]),
        (f"xgbuildup_table_{chain_player}", float(chain_table["xgbuildup"])),
    ]
    return pd.DataFrame(rows, columns=["check", "value"])


def export() -> None:
    tables = build_tables()
    summary = build_summary(tables)
    players = player_table(tables)
    summary.to_csv(SUMMARY_FILE, index=False)
    consistency_table(summary).to_csv(CONSISTENCY_FILE, index=False)
    tables["shots"].to_csv(SHOTS_FILE, index=False)
    tables["entries"].to_csv(ENTRIES_FILE, index=False)
    england_chance_passes(tables["passes"]).to_csv(CHANCE_PASSES_FILE, index=False)
    england_players(players).to_csv(PLAYERS_FILE, index=False)
    tables["xt"][tables["xt"]["team"] == TEAM].to_csv(XT_ACTIONS_FILE, index=False)
    xt_zone_table(tables["xt"]).to_csv(XT_ZONES_FILE, index=False)
    sanity_checks(tables, players).to_csv(SANITY_FILE, index=False)


if __name__ == "__main__":
    export()
