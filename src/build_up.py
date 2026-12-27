import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.path import Path as PolygonPath

from download_data import MATCHES_FILE, all_match_ids
from england_positions import MAX_PERIOD, RAW_DIR, TEAM
from match_timeline import goal_diff_before, goal_events, state_of

PROCESSED_DIR = RAW_DIR.parent / "processed"
OWN_THIRD_X = 40.0
FINAL_THIRD_X = 80.0
BOX_X = 102.0
BOX_Y = (18.0, 62.0)
METRES_PER_YARD = 0.9144
WYSCOUT_HIGH_LONG_METRES = 25.0
WYSCOUT_GROUND_LONG_METRES = 45.0
HIGH_LONG_YARDS = WYSCOUT_HIGH_LONG_METRES / METRES_PER_YARD
GROUND_LONG_YARDS = WYSCOUT_GROUND_LONG_METRES / METRES_PER_YARD
HIGH_PASS = "High Pass"
OPTA_LONG_PASS_METRES = 32.0
OPTA_LONG_YARDS = OPTA_LONG_PASS_METRES / METRES_PER_YARD
LANE_EDGES = (80 / 3, 160 / 3)
GRID_STEP = 1.0
GOALKEEPER = "Goalkeeper"
OPPONENT_BINS = ("0-1", "2-3", "4+")
PRESSURE_WINDOWS = (5, 10)
PRESSED_WINDOW = 5
PRESSED_MIN_PRESSURES = 1
MIN_COVERAGE_360 = 0.5
PRESSURE_LEVELS = ("not pressed", "pressed")
FIRST_PASS_CLASSES = ("short", "long")
START_TYPES = ("goal_kick", "keeper", "recovery_other")
AERIAL_WINDOW = 5.0
ON_BALL_TYPES = ("Pass", "Carry", "Dribble", "Shot", "Ball Receipt*")
INJURY_CLEARANCE = "Injury Clearance"
DROP_BALL = "Referee Ball-Drop"
EXCLUDED_LOSS_TYPES = ("injury_clearance", "drop_ball")
LOSS_TYPES = ("open_play", "throw_in_conceded", "foul_conceded", "corner_conceded", "offside", *EXCLUDED_LOSS_TYPES)
RESTART_LOSS_TYPES = {"From Throw In": "throw_in_conceded", "From Free Kick": "foul_conceded", "From Corner": "corner_conceded"}
GAME_STATES = ("losing", "drawing", "winning")
GAME_STATE_PERIODS = (1, 2)
REGULAR_PERIODS = (1, 2)
EXTRA_PERIODS = (3, 4)
OWN_THIRD_BINS = ("0-2", "3-4", "5+")
LOSS_COLUMNS = ["loss_event_type", "loss_how", "loss_player", "loss_position", "loss_x", "loss_y"]
LANES = ("left", "centre", "right")
POSITION_GROUPS = (
    ("Goalkeeper", "Goalkeeper"),
    ("Center Back", "Centre back"),
    ("Wing Back", "Full/wing back"),
    ("Back", "Full/wing back"),
    ("Defensive Midfield", "Defensive/central midfield"),
    ("Center Midfield", "Defensive/central midfield"),
)
OTHER_POSITION_GROUP = "Other (attacking mid, wide, forward)"
FINE_POSITION_GROUPS = (
    ("Goalkeeper", "GK"),
    ("Center Back", "CB"),
    ("Back", "FB"),
    ("Defensive Midfield", "DM/CM"),
    ("Center Midfield", "DM/CM"),
    ("Attacking Midfield", "AM"),
    ("Wing", "Wide"),
    ("Midfield", "Wide"),
    ("Forward", "FW"),
)
FINE_GROUPS = ("GK", "CB", "FB", "DM/CM", "Wide", "AM", "FW")
SEQUENCE_PASSES = 3
INCOMPLETE_NODE = "x"
NO_NODE = "?"
STAGES = (("Group Stage", "group"),)
KNOCKOUT = "knockout"
STAGE_LEVELS = ("group", KNOCKOUT)
STAGE_METRICS = (
    "pct_build_ups_of_possessions",
    "pct_long",
    "pct_short_lane_left",
    "pct_short_lane_centre",
    "pct_short_lane_right",
    "pct_reach_final",
    "pct_lost_own_third",
    "xg_per_build_up",
)
LOSS_HOW = (
    "pass_out",
    "pass_incomplete",
    "miscontrol",
    "dispossessed",
    "dribble_lost",
    "duel_lost",
    "clearance",
    "error",
    "foul",
    "other",
)
LOSING_PASS_OUTCOMES = {"Out": "pass_out", "Incomplete": "pass_incomplete", "Unknown": "pass_incomplete", "Pass Offside": "pass_incomplete"}
GOAL_CENTRE = (120.0, 40.0)
HALFWAY_X = 60.0
PROGRESSIVE_METRES = {"own": 30.0, "different": 15.0, "opponent": 10.0}

WON_OUTCOMES = ("complete", "retained", "restart_team")
LANDING_BANDS = ((60.0, "own_half"), (80.0, "middle_opp_half"), (121.0, "final_third"))
SETUP_RADIUS = 30.0
SETUP_NEAR_BINS = ("0-1", "2+")
SPLIT_METRICS = (
    "pct_of_first_passes",
    "pct_pressed_5s",
    "pct_reach_middle",
    "pct_reach_final",
    "pct_box_entry",
    "pct_lost_own_third",
    "pct_lost_own_third_open_play",
    "xg_per_build_up",
    "xg_against_after_loss_per_build_up",
    "xg_against_per_loss",
)
STATE_METRICS = (
    "pct_of_build_ups",
    "pct_long",
    "pct_reach_final",
    "pct_lost_own_third",
    "xg_per_build_up",
    "xg_against_after_loss_per_build_up",
)
LANE_METRICS = (
    "pct_of_first_passes",
    "pct_first_pass_complete",
    "pct_reach_middle",
    "pct_reach_final",
    "pct_lost_own_third",
    "xg_per_build_up",
)
LONG_METRICS = (
    "pct_won",
    "pct_complete",
    "pct_retained",
    "pct_restart_team",
    "pct_lost",
    "pct_aerial_contest",
    "pct_aerial_won_of_contests",
    "pct_land_left",
    "pct_land_centre",
    "pct_land_right",
    "pct_land_own_half",
    "pct_land_middle_opp_half",
    "pct_land_final_third",
)


def own_third_grid(step: float = GRID_STEP) -> np.ndarray:
    xs = np.arange(step / 2, OWN_THIRD_X, step)
    ys = np.arange(step / 2, 80.0, step)
    grid_x, grid_y = np.meshgrid(xs, ys)
    return np.column_stack([grid_x.ravel(), grid_y.ravel()])


GRID = own_third_grid()


def load_match(match_id: int, raw_dir: Path = RAW_DIR) -> list[dict]:
    raw = json.loads((raw_dir / "events" / f"{match_id}.json").read_text(encoding="utf-8"))
    return sorted((e for e in raw if e["period"] <= MAX_PERIOD), key=lambda e: e["index"])


def load_frames(match_id: int, raw_dir: Path = RAW_DIR) -> dict[str, dict]:
    path = raw_dir / "three-sixty" / f"{match_id}.json"
    if not path.exists():
        return {}
    return {frame["event_uuid"]: frame for frame in json.loads(path.read_text(encoding="utf-8"))}


def match_teams(matches_file: Path = MATCHES_FILE) -> dict[int, tuple[str, str]]:
    return {
        m["match_id"]: (m["home_team"]["home_team_name"], m["away_team"]["away_team_name"])
        for m in json.loads(matches_file.read_text(encoding="utf-8"))
    }


def played_minutes(events: list[dict]) -> float:
    total = 0.0
    for period in range(1, MAX_PERIOD + 1):
        starts = [e for e in events if e["type"]["name"] == "Half Start" and e["period"] == period]
        ends = [e for e in events if e["type"]["name"] == "Half End" and e["period"] == period]
        if starts and ends:
            total += (ends[0]["minute"] + ends[0]["second"] / 60) - (starts[0]["minute"] + starts[0]["second"] / 60)
    return total


def timestamp_seconds(event: dict) -> float:
    hours, minutes, seconds = event["timestamp"].split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def opponent_pressures_within(chain: list[dict], opponent: str, window: float) -> int:
    start = chain[0]
    start_time = timestamp_seconds(start)
    return sum(
        1
        for e in chain
        if e["type"]["name"] == "Pressure"
        and e["team"]["name"] == opponent
        and e["period"] == start["period"]
        and timestamp_seconds(e) - start_time <= window
    )


def lane_of(y: float | None) -> str | None:
    if y is None:
        return None
    if y < LANE_EDGES[0]:
        return "left"
    if y <= LANE_EDGES[1]:
        return "centre"
    return "right"


def third_of(x: float | None) -> str | None:
    if x is None:
        return None
    if x < OWN_THIRD_X:
        return "own"
    if x < FINAL_THIRD_X:
        return "middle"
    return "final"


def opponent_bin(count: float | None) -> str | None:
    if count is None or pd.isna(count):
        return None
    if count <= 1:
        return OPPONENT_BINS[0]
    if count <= 3:
        return OPPONENT_BINS[1]
    return OPPONENT_BINS[2]


def visible_polygon(frame: dict) -> PolygonPath | None:
    area = frame.get("visible_area") or []
    if len(area) < 6:
        return None
    return PolygonPath(np.array(area, dtype=float).reshape(-1, 2))


def own_third_coverage(frame: dict) -> float:
    polygon = visible_polygon(frame)
    if polygon is None:
        return 0.0
    return float(polygon.contains_points(GRID).mean())


def visible_opponents_own_third(frame: dict) -> int:
    return sum(
        1
        for player in frame.get("freeze_frame", [])
        if not player["teammate"] and not player["keeper"] and player["location"][0] < OWN_THIRD_X
    )


def is_counted_location(event: dict) -> bool:
    if "location" not in event:
        return False
    if event["type"]["name"] == "Ball Receipt*" and "outcome" in event.get("ball_receipt", {}):
        return False
    return True


def is_long_wyscout(length: float, height: str) -> bool:
    return length > (HIGH_LONG_YARDS if height == HIGH_PASS else GROUND_LONG_YARDS)


def is_long_opta(length: float) -> bool:
    return length >= OPTA_LONG_YARDS


def pass_class(length: float, height: str) -> str:
    return FIRST_PASS_CLASSES[1] if is_long_wyscout(length, height) else FIRST_PASS_CLASSES[0]


def position_group(position: str | None) -> str | None:
    if position is None or pd.isna(position):
        return None
    return next((group for key, group in POSITION_GROUPS if key in position), OTHER_POSITION_GROUP)


def pass_outcome_name(event: dict) -> str | None:
    if event["type"]["name"] != "Pass":
        return None
    return event["pass"].get("outcome", {}).get("name")


def last_on_ball(chain: list[dict], team: str) -> dict | None:
    on_ball = [e for e in chain if is_on_ball(e, team)]
    return on_ball[-1] if on_ball else None


def ends_with_injury_clearance(chain: list[dict], team: str) -> bool:
    last = last_on_ball(chain, team)
    return last is not None and pass_outcome_name(last) == INJURY_CLEARANCE


def loss_type(chain: list[dict], next_chain: list[dict], team: str) -> str:
    if ends_with_injury_clearance(chain, team):
        return "injury_clearance"
    team_events = [e for e in chain if e["team"]["name"] == team]
    if next_chain[0]["type"]["name"] == DROP_BALL or (team_events and team_events[-1]["type"]["name"] == DROP_BALL):
        return "drop_ball"
    if any(e["type"]["name"] == "Offside" and e["team"]["name"] == team for e in chain) or any(
        pass_outcome_name(e) == "Pass Offside" and e["team"]["name"] == team for e in chain
    ):
        return "offside"
    return RESTART_LOSS_TYPES.get(next_chain[0]["play_pattern"]["name"], "open_play")


def excluded_start(first: dict, first_pass: dict | None, previous_chain: list[dict] | None, team: str) -> str | None:
    if first["type"]["name"] == DROP_BALL:
        return "drop_ball"
    if first_pass is not None and pass_outcome_name(first_pass) == INJURY_CLEARANCE:
        return "kicked_out_for_injury"
    if previous_chain is not None and previous_chain[0]["possession_team"]["name"] != team:
        previous_team = previous_chain[0]["possession_team"]["name"]
        if previous_chain[-1]["period"] == first["period"] and ends_with_injury_clearance(previous_chain, previous_team):
            return "after_injury_return"
    return None


def controlled_point(event: dict) -> list[float] | None:
    kind = event["type"]["name"]
    if kind == "Pass":
        return None if "outcome" in event["pass"] else event["pass"]["end_location"][:2]
    if kind == "Carry":
        return event["carry"]["end_location"][:2]
    if kind == "Ball Receipt*":
        return None if "outcome" in event.get("ball_receipt", {}) else event["location"][:2]
    if kind == "Shot":
        return event["location"][:2]
    if kind == "Dribble":
        return event["location"][:2] if event["dribble"].get("outcome", {}).get("name") == "Complete" else None
    return None


def controlled_points(own: list[dict]) -> list[list[float]]:
    return [point for point in map(controlled_point, own) if point is not None]


def start_type(first: dict) -> str:
    if first["type"]["name"] == "Pass" and first["pass"].get("type", {}).get("name") == "Goal Kick":
        return "goal_kick"
    if first["play_pattern"]["name"] == "From Keeper" or first.get("position", {}).get("name") == GOALKEEPER:
        return "keeper"
    return "recovery_other"


def start_detail(first: dict) -> str:
    kind = first["type"]["name"]
    if kind == "Pass" and "type" in first["pass"]:
        return f"Pass: {first['pass']['type']['name']}"
    return kind


def shots_xg(events: list[dict], team: str) -> tuple[int, float]:
    shots = [e for e in events if e["type"]["name"] == "Shot" and e["team"]["name"] == team]
    return len(shots), float(sum(s["shot"].get("statsbomb_xg", 0.0) for s in shots))


def split_possessions(events: list[dict]) -> list[tuple[int, list[dict]]]:
    grouped: dict[int, list[dict]] = {}
    for event in events:
        grouped.setdefault(event["possession"], []).append(event)
    return sorted(grouped.items())


def is_on_ball(event: dict, team: str) -> bool:
    if event["team"]["name"] != team or event["type"]["name"] not in ON_BALL_TYPES:
        return False
    return not (event["type"]["name"] == "Ball Receipt*" and "outcome" in event.get("ball_receipt", {}))


def aerial_result(event: dict, team: str) -> bool | None:
    kind = event["type"]["name"]
    if kind == "Duel" and event.get("duel", {}).get("type", {}).get("name") == "Aerial Lost":
        return event["team"]["name"] != team
    details = event.get(kind.lower())
    if isinstance(details, dict) and details.get("aerial_won"):
        return event["team"]["name"] == team
    return None


def landing_band(x: float | None) -> str | None:
    if x is None:
        return None
    return next(label for upper, label in LANDING_BANDS if x < upper)


def first_pass_follow_up(first_pass: dict | None, chain: list[dict], next_chain: list[dict] | None, following: list[dict], team: str) -> dict:
    if first_pass is None:
        return {}
    later_in_chain = [e for e in chain if e["index"] > first_pass["index"]]
    if "outcome" not in first_pass["pass"]:
        outcome = "complete"
    elif any(is_on_ball(e, team) for e in later_in_chain):
        outcome = "retained"
    elif next_chain is None or next_chain[0]["period"] != first_pass["period"]:
        outcome = "period_end"
    elif next_chain[0]["type"]["name"] == DROP_BALL:
        outcome = "stoppage"
    elif next_chain[0]["possession_team"]["name"] == team:
        outcome = "restart_team"
    else:
        outcome = "lost"
    pass_time = timestamp_seconds(first_pass)
    window = [
        e
        for e in following
        if e["period"] == first_pass["period"]
        and timestamp_seconds(e) - pass_time <= AERIAL_WINDOW
    ]
    aerials = [(e, aerial_result(e, team)) for e in window if aerial_result(e, team) is not None]
    team_contestants = [e["player"]["name"] for e, _ in aerials if e["team"]["name"] == team]
    opponent_contestants = [e["player"]["name"] for e, _ in aerials if e["team"]["name"] != team]
    recipient = first_pass["pass"].get("recipient", {}).get("name")
    if recipient is not None:
        target, target_source = recipient, "recipient"
    elif team_contestants:
        target, target_source = team_contestants[0], "aerial_contest"
    else:
        target, target_source = None, None
    return {
        "first_pass_follow_up": outcome,
        "first_pass_won": outcome in WON_OUTCOMES,
        "first_pass_aerial_contest": bool(aerials),
        "first_pass_aerial_won": aerials[0][1] if aerials else None,
        "first_pass_aerial_team_player": team_contestants[0] if team_contestants else None,
        "first_pass_aerial_opponent_player": opponent_contestants[0] if opponent_contestants else None,
        "first_pass_target": target,
        "first_pass_target_source": target_source,
        "first_pass_end_band": landing_band(first_pass["pass"]["end_location"][0]),
    }


def frame_setup(frame: dict, origin: list[float]) -> dict:
    mates = [
        p["location"]
        for p in frame.get("freeze_frame", [])
        if p["teammate"] and not p.get("actor", False) and not p["keeper"]
    ]
    return {
        "frame_mates_near_passer": sum(np.hypot(m[0] - origin[0], m[1] - origin[1]) <= SETUP_RADIUS for m in mates),
        "frame_outfield_mates_own_third": sum(m[0] < OWN_THIRD_X for m in mates),
        "frame_mates_visible": len(mates),
    }


def first_pass_fields(first_pass: dict | None, frames: dict[str, dict]) -> dict:
    if first_pass is None:
        return {"first_pass_id": None, "has_frame": False}
    details = first_pass["pass"]
    end_x, end_y = details["end_location"]
    frame = frames.get(first_pass["id"])
    length = details["length"]
    kind = pass_class(length, details["height"]["name"])
    return {
        "first_pass_id": first_pass["id"],
        "first_pass_player": first_pass["player"]["name"],
        "first_pass_position": first_pass["position"]["name"],
        "first_pass_x": first_pass["location"][0],
        "first_pass_y": first_pass["location"][1],
        "first_pass_end_x": end_x,
        "first_pass_end_y": end_y,
        "first_pass_length": length,
        "first_pass_class": kind,
        "first_pass_long": kind == FIRST_PASS_CLASSES[1],
        "first_pass_long_not_forward": kind == FIRST_PASS_CLASSES[1] and end_x <= first_pass["location"][0],
        "first_pass_height": details["height"]["name"],
        "first_pass_type": details.get("type", {}).get("name"),
        "first_pass_under_pressure": bool(first_pass.get("under_pressure", False)),
        "first_pass_end_lane": lane_of(end_y),
        "first_pass_end_third": third_of(end_x),
        "first_pass_recipient": details.get("recipient", {}).get("name"),
        "first_pass_outcome": details.get("outcome", {}).get("name", "Complete"),
        "first_pass_complete": "outcome" not in details,
        "has_frame": frame is not None,
        "opponents_visible": visible_opponents_own_third(frame) if frame is not None else None,
        "coverage": own_third_coverage(frame) if frame is not None else None,
        **(frame_setup(frame, first_pass["location"]) if frame is not None else {}),
    }


def recipient_positions(events: list[dict]) -> dict[str, str]:
    receipts: dict[str, str] = {}
    for event in events:
        if event["type"]["name"] == "Ball Receipt*" and "position" in event:
            for related in event.get("related_events", []):
                receipts[related] = event["position"]["name"]
    return receipts


def match_build_ups(match_id: int, home_away: tuple[str, str]) -> list[dict]:
    events = load_match(match_id)
    frames = load_frames(match_id)
    receipt_position = recipient_positions(events)
    position_of = {e["id"]: i for i, e in enumerate(events)}
    possessions = split_possessions(events)
    goals = {team: goal_events(events, team) for team in home_away}
    rows = []
    for position_in_list, (possession_id, chain) in enumerate(possessions):
        team = chain[0]["possession_team"]["name"]
        opponent = home_away[1] if team == home_away[0] else home_away[0]
        own = [e for e in chain if e["team"]["name"] == team]
        located = [e for e in own if is_counted_location(e)]
        if not located or located[0]["location"][0] >= OWN_THIRD_X:
            continue
        first = located[0]
        passes = [e for e in own if e["type"]["name"] == "Pass"]
        first_pass = passes[0] if passes else None
        points = controlled_points(own)
        max_x = max((x for x, _ in points), default=np.nan)
        box_entry = any(x >= BOX_X and BOX_Y[0] <= y <= BOX_Y[1] for x, y in points)
        n_shots, xg = shots_xg(chain, team)
        next_chain = possessions[position_in_list + 1][1] if position_in_list + 1 < len(possessions) else None
        previous_chain = possessions[position_in_list - 1][1] if position_in_list > 0 else None
        lost_own_third_raw = False
        kind_of_loss = None
        xg_against = 0.0
        next_start_x_opponent = None
        if next_chain is not None and next_chain[0]["possession_team"]["name"] == opponent and next_chain[0]["period"] == chain[-1]["period"]:
            opponent_located = [e for e in next_chain if e["team"]["name"] == opponent and is_counted_location(e)]
            if opponent_located:
                next_start_x_opponent = opponent_located[0]["location"][0]
                lost_own_third_raw = next_start_x_opponent > FINAL_THIRD_X
            if lost_own_third_raw:
                kind_of_loss = loss_type(chain, next_chain, team)
        lost_own_third = lost_own_third_raw and kind_of_loss not in EXCLUDED_LOSS_TYPES
        if lost_own_third:
            xg_against = shots_xg(next_chain, opponent)[1]
        goal_diff = goal_diff_before(goals[team], first["index"])
        row = {
            "match_id": match_id,
            "team": team,
            "opponent": opponent,
            "possession": possession_id,
            "period": first["period"],
            "minute": first["minute"],
            "second": first["second"],
            "play_pattern": first["play_pattern"]["name"],
            "start_type": start_type(first),
            "start_detail": start_detail(first),
            "excluded_start": excluded_start(first, first_pass, previous_chain, team),
            "goal_diff": goal_diff,
            "game_state": state_of(goal_diff),
            "start_player": first.get("player", {}).get("name"),
            "start_position": first.get("position", {}).get("name"),
            "start_x": first["location"][0],
            "start_y": first["location"][1],
            **first_pass_fields(first_pass, frames),
            "first_pass_recipient_position": receipt_position.get(first_pass["id"]) if first_pass else None,
            **first_pass_follow_up(
                first_pass,
                chain,
                next_chain,
                events[position_of[first_pass["id"]] + 1 : position_of[first_pass["id"]] + 60] if first_pass else [],
                team,
            ),
            "n_team_events": len(own),
            "n_controlled_points": len(points),
            "max_x": max_x,
            "reached_middle_third": bool(max_x >= OWN_THIRD_X),
            "reached_final_third": bool(max_x >= FINAL_THIRD_X),
            "box_entry": box_entry,
            "ended_in_shot": n_shots > 0,
            "n_shots": n_shots,
            "xg": xg,
            "next_possession_opponent_start_x": next_start_x_opponent,
            "lost_own_third_raw": lost_own_third_raw,
            "loss_type": kind_of_loss,
            "lost_own_third": lost_own_third,
            "lost_own_third_open_play": lost_own_third and kind_of_loss == "open_play",
            "xg_against_after_loss": xg_against,
            **{
                f"opp_pressures_{window}s": opponent_pressures_within(chain, opponent, window)
                for window in PRESSURE_WINDOWS
            },
        }
        rows.append(row)
    return rows


def build_possessions(match_ids: list[int] | None = None, include_excluded: bool = False) -> pd.DataFrame:
    ids = match_ids if match_ids is not None else all_match_ids()
    teams = match_teams()
    rows = [row for match_id in ids for row in match_build_ups(match_id, teams[match_id])]
    frame = pd.DataFrame(rows)
    if not include_excluded:
        frame = frame[frame["excluded_start"].isna()].reset_index(drop=True)
    frame["first_pass_recipient_group"] = frame["first_pass_recipient_position"].map(position_group)
    frame["first_pass_passer_group"] = frame["first_pass_position"].map(position_group)
    frame["opponents_bin"] = frame["opponents_visible"].map(opponent_bin)
    pressed = frame[f"opp_pressures_{PRESSED_WINDOW}s"] >= PRESSED_MIN_PRESSURES
    frame["pressure_level_events"] = np.where(pressed, PRESSURE_LEVELS[1], PRESSURE_LEVELS[0])
    frame["eligible_360"] = frame["has_frame"] & (frame["coverage"] >= MIN_COVERAGE_360)
    median = median_visible_360(frame)
    frame["opponents_level_360"] = np.where(
        frame["eligible_360"], np.where(frame["opponents_visible"] > median, "high", "low"), None
    )
    return frame


def median_visible_360(possessions: pd.DataFrame) -> float:
    eligible = possessions["has_frame"] & (possessions["coverage"] >= MIN_COVERAGE_360)
    return float(possessions.loc[eligible, "opponents_visible"].median())


def team_possession_counts(match_ids: list[int] | None = None, periods: tuple[int, ...] | None = None) -> pd.Series:
    ids = match_ids if match_ids is not None else all_match_ids()
    counts: dict[str, int] = {}
    for match_id in ids:
        for _, chain in split_possessions(load_match(match_id)):
            team = chain[0]["possession_team"]["name"]
            if periods is not None and chain[0]["period"] not in periods:
                continue
            if any(e["team"]["name"] == team and is_counted_location(e) for e in chain):
                counts[team] = counts.get(team, 0) + 1
    return pd.Series(counts, name="possessions")


def team_minutes(match_ids: list[int] | None = None) -> pd.Series:
    ids = match_ids if match_ids is not None else all_match_ids()
    teams = match_teams()
    rows = []
    for match_id in ids:
        minutes = played_minutes(load_match(match_id))
        rows.extend({"team": team, "match_id": match_id, "minutes": minutes} for team in teams[match_id])
    return pd.DataFrame(rows).groupby("team")["minutes"].sum()


def share_metrics(data: pd.DataFrame) -> pd.Series:
    with_pass = data[data["first_pass_class"].isin(FIRST_PASS_CLASSES)]
    lanes = with_pass["first_pass_end_lane"].value_counts(normalize=True).reindex(["left", "centre", "right"], fill_value=0)
    return pd.Series(
        {
            "n": len(data),
            "pct_long_first_pass": with_pass["first_pass_long"].astype(bool).mean() * 100,
            "pct_lane_left": lanes["left"] * 100,
            "pct_lane_centre": lanes["centre"] * 100,
            "pct_lane_right": lanes["right"] * 100,
            "pct_reach_middle": data["reached_middle_third"].mean() * 100,
            "pct_reach_final": data["reached_final_third"].mean() * 100,
            "pct_lost_own_third": data["lost_own_third"].mean() * 100,
            "pct_lost_own_third_open_play": data["lost_own_third_open_play"].mean() * 100,
            "xg_per_build_up": data["xg"].mean(),
            "xg_against_after_loss_per_build_up": data["xg_against_after_loss"].mean(),
        }
    )


def team_summary(possessions: pd.DataFrame, team_possessions: pd.Series, minutes: pd.Series) -> pd.DataFrame:
    grouped = possessions.groupby("team")
    shares = grouped.apply(share_metrics, include_groups=False).drop(columns="n")
    goal_kicks = possessions[(possessions["start_type"] == "goal_kick") & possessions["first_pass_class"].isin(FIRST_PASS_CLASSES)]
    losses = possessions[possessions["lost_own_third"]]
    summary = pd.DataFrame(
        {
            "possessions": team_possessions,
            "build_ups": grouped.size(),
            "pct_build_ups_of_possessions": grouped.size() / team_possessions * 100,
            **shares.to_dict(orient="series"),
            "pct_long_goal_kicks": goal_kicks["first_pass_long"].astype(bool).groupby(goal_kicks["team"]).mean() * 100,
            "pct_box_entry": grouped["box_entry"].mean() * 100,
            "xg_against_per_loss": losses.groupby("team")["xg_against_after_loss"].mean(),
            "minutes": minutes,
            "build_ups_per90": grouped.size() / minutes * 90,
        }
    )
    return summary


def england_vs_tournament(summary: pd.DataFrame, team: str = TEAM) -> pd.DataFrame:
    metrics = summary.drop(columns=["minutes", "build_ups", "possessions"])
    ranks = metrics.rank(ascending=False, method="min")
    return pd.DataFrame(
        {
            team: metrics.loc[team],
            "mean_per_team": metrics.mean(),
            "median_per_team": metrics.median(),
            "min": metrics.min(),
            "max": metrics.max(),
            f"{team}_rank_of_{len(metrics)}_(1=highest)": ranks.loc[team].astype(int),
        }
    )


def build_up_metrics(data: pd.DataFrame, first_passes: int) -> dict:
    losses = data[data["lost_own_third"]]
    return {
        "n": len(data),
        "pct_of_first_passes": len(data) / first_passes * 100 if first_passes else np.nan,
        "pct_of_build_ups": len(data) / first_passes * 100 if first_passes else np.nan,
        "pct_long": data["first_pass_long"].astype(bool).mean() * 100 if len(data) else np.nan,
        "pct_first_pass_complete": data["first_pass_complete"].astype(bool).mean() * 100 if len(data) else np.nan,
        "pct_lost_own_third_open_play": data["lost_own_third_open_play"].mean() * 100,
        "pct_pressed_5s": (data[f"opp_pressures_{PRESSED_WINDOW}s"] >= PRESSED_MIN_PRESSURES).mean() * 100,
        "pct_reach_middle": data["reached_middle_third"].mean() * 100,
        "pct_reach_final": data["reached_final_third"].mean() * 100,
        "pct_box_entry": data["box_entry"].mean() * 100,
        "pct_lost_own_third": data["lost_own_third"].mean() * 100,
        "xg_per_build_up": data["xg"].mean(),
        "xg_against_after_loss_per_build_up": data["xg_against_after_loss"].mean(),
        "n_losses": len(losses),
        "xg_against_per_loss": losses["xg_against_after_loss"].mean() if len(losses) else np.nan,
    }


def with_first_pass(possessions: pd.DataFrame) -> pd.DataFrame:
    data = possessions[possessions["first_pass_id"].notna()].copy()
    data["first_pass_long"] = data["first_pass_long"].astype(bool)
    return data


def short_or_long(possessions: pd.DataFrame) -> pd.DataFrame:
    data = with_first_pass(possessions)
    return data[data["first_pass_class"].isin(FIRST_PASS_CLASSES)]


def split_table(data: pd.DataFrame, teams: list[str], column: str, levels: tuple[str, ...], start: str) -> pd.DataFrame:
    rows = []
    for team in teams:
        team_data = data[data["team"] == team]
        for label in ("all", *levels):
            subset = team_data if label == "all" else team_data[team_data[column] == label]
            metrics = build_up_metrics(subset, len(team_data))
            if label == "all":
                metrics["pct_of_first_passes"] = np.nan
                metrics["pct_of_build_ups"] = np.nan
            rows.append({"team": team, "start_type": start, "first_pass": label, **metrics})
    return pd.DataFrame(rows)


def split_by_length(possessions: pd.DataFrame, start: str = "all") -> pd.DataFrame:
    data = short_or_long(possessions)
    if start != "all":
        data = data[data["start_type"] == start]
    return split_table(data, sorted(possessions["team"].unique()), "first_pass_class", FIRST_PASS_CLASSES, start)


def split_short_by_lane(possessions: pd.DataFrame) -> pd.DataFrame:
    data = short_or_long(possessions)
    data = data[data["first_pass_class"] == FIRST_PASS_CLASSES[0]]
    return split_table(data, sorted(possessions["team"].unique()), "first_pass_end_lane", LANES, "short_lane")


def split_by_game_state(possessions: pd.DataFrame) -> pd.DataFrame:
    data = short_or_long(possessions)
    data = data[data["period"].isin(GAME_STATE_PERIODS)]
    return split_table(data, sorted(possessions["team"].unique()), "game_state", GAME_STATES, "game_state_p1_2")


def loss_type_counts(possessions: pd.DataFrame, team: str = TEAM) -> pd.DataFrame:
    raw = possessions[possessions["lost_own_third_raw"]]
    table = pd.DataFrame(
        {
            team: raw[raw["team"] == team]["loss_type"].value_counts(),
            "all_teams": raw["loss_type"].value_counts(),
        }
    ).reindex(list(LOSS_TYPES)).fillna(0).astype(int)
    table["counted_as_loss"] = [loss not in EXCLUDED_LOSS_TYPES for loss in table.index]
    return table


def per_match(possessions: pd.DataFrame, team: str = TEAM) -> pd.DataFrame:
    data = short_or_long(possessions)
    team_data = data[data["team"] == team]
    return team_data.groupby(["match_id", "opponent"]).agg(
        n=("first_pass_long", "size"),
        pct_long=("first_pass_long", lambda s: s.astype(bool).mean() * 100),
        pct_reach_final=("reached_final_third", "mean"),
        pct_lost_own_third=("lost_own_third", "mean"),
    ).assign(
        pct_reach_final=lambda d: d["pct_reach_final"] * 100,
        pct_lost_own_third=lambda d: d["pct_lost_own_third"] * 100,
    )


def consistency(matches: pd.DataFrame, tournament_means: pd.Series) -> pd.DataFrame:
    rows = []
    for metric, mean in tournament_means.items():
        above = int((matches[metric] > mean).sum())
        rows.append({"metric": metric, "tournament_mean_per_team": mean, "matches_above_mean": above, "matches": len(matches)})
    return pd.DataFrame(rows).set_index("metric")


def long_pass_metrics(data: pd.DataFrame) -> dict:
    outcomes = data["first_pass_follow_up"].value_counts(normalize=True)
    lanes = data["first_pass_end_lane"].value_counts(normalize=True)
    bands = data["first_pass_end_band"].value_counts(normalize=True)
    contests = data[data["first_pass_aerial_contest"].astype(bool)]
    return {
        "n": len(data),
        "pct_won": data["first_pass_won"].astype(bool).mean() * 100 if len(data) else np.nan,
        **{f"pct_{outcome}": outcomes.get(outcome, 0.0) * 100 if len(data) else np.nan for outcome in ("complete", "retained", "restart_team", "lost")},
        "pct_aerial_contest": len(contests) / len(data) * 100 if len(data) else np.nan,
        "n_aerial_contests": len(contests),
        "pct_aerial_won_of_contests": contests["first_pass_aerial_won"].astype(bool).mean() * 100 if len(contests) else np.nan,
        **{f"pct_land_{lane}": lanes.get(lane, 0.0) * 100 if len(data) else np.nan for lane in ("left", "centre", "right")},
        **{f"pct_land_{band}": bands.get(band, 0.0) * 100 if len(data) else np.nan for _, band in LANDING_BANDS},
    }


def long_pass_table(possessions: pd.DataFrame, start: str = "all") -> pd.DataFrame:
    data = with_first_pass(possessions)
    data = data[data["first_pass_long"]]
    if start != "all":
        data = data[data["start_type"] == start]
    rows = [
        {"team": team, "start_type": start, "first_pass": "long", **long_pass_metrics(data[data["team"] == team])}
        for team in sorted(possessions["team"].unique())
    ]
    return pd.DataFrame(rows)


def compare_teams(per_team: pd.DataFrame, metrics: tuple[str, ...], team: str = TEAM) -> pd.DataFrame:
    rows = []
    for (start, first_pass), cell in per_team.groupby(["start_type", "first_pass"], sort=False):
        cell = cell.set_index("team")
        for metric in metrics:
            values = cell[metric].astype(float)
            ranks = values.rank(ascending=False, method="min")
            rows.append(
                {
                    "start_type": start,
                    "first_pass": first_pass,
                    "metric": metric,
                    team: values.get(team, np.nan),
                    "mean_per_team": values.mean(),
                    "median_per_team": values.median(),
                    "rank": ranks.get(team, np.nan),
                    "rank_of": int(values.notna().sum()),
                    f"n_{team}": int(cell.loc[team, "n"]) if team in cell.index else 0,
                    "n_pooled": int(cell["n"].sum()),
                }
            )
    return pd.DataFrame(rows)


def setup_bin(count: float | None) -> str | None:
    if count is None or pd.isna(count):
        return None
    return SETUP_NEAR_BINS[0] if count <= 1 else SETUP_NEAR_BINS[1]


def goal_kick_setup(possessions: pd.DataFrame) -> pd.DataFrame:
    data = short_or_long(possessions)
    data = data[(data["start_type"] == "goal_kick") & data["has_frame"].astype(bool)].copy()
    data["mates_near_bin"] = data["frame_mates_near_passer"].map(setup_bin)
    return data


def cue_table(goal_kicks: pd.DataFrame, column: str, levels: tuple[str, ...], team: str = TEAM) -> pd.DataFrame:
    rows = []
    for group, data in ((team, goal_kicks[goal_kicks["team"] == team]), ("All teams", goal_kicks)):
        for level in levels:
            cell = data[data[column] == level]
            rows.append({"group": group, column: level, "n": len(cell), "pct_long": cell["first_pass_long"].mean() * 100 if len(cell) else np.nan})
    return pd.DataFrame(rows).pivot(index=column, columns="group", values=["n", "pct_long"]).reindex(list(levels))


def tidy_summary(tables: list[pd.DataFrame], team: str = TEAM) -> pd.DataFrame:
    rows = []
    for table in tables:
        for _, row in table.iterrows():
            if pd.isna(row[team]) and pd.isna(row["mean_per_team"]):
                continue
            split = row["first_pass"] if row["start_type"] == "all" else f"{row['start_type']}/{row['first_pass']}"
            base = {"metric": row["metric"], "split": split, "start_type": row["start_type"], "first_pass": row["first_pass"]}
            rows.append({"team": team, **base, "value": row[team], "n": row[f"n_{team}"], "rank": row["rank"], "rank_of": row["rank_of"]})
            tournament = row["tournament_label"] if "tournament_label" in row and pd.notna(row["tournament_label"]) else "Tournament mean"
            rows.append({"team": tournament, **base, "value": row["mean_per_team"], "n": row["n_pooled"], "rank": np.nan, "rank_of": row["rank_of"]})
    tidy = pd.DataFrame(rows)
    tidy["rank"] = tidy["rank"].astype("Int64")
    return tidy[["team", "metric", "split", "start_type", "first_pass", "value", "n", "rank", "rank_of"]]


def export_summary(tidy: pd.DataFrame, out_dir: Path = PROCESSED_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "build_up_summary.csv"
    tidy.to_csv(path, index=False)
    return path


def goalkeeper_passes(match_ids: list[int] | None = None) -> pd.DataFrame:
    ids = match_ids if match_ids is not None else all_match_ids()
    rows = []
    for match_id in ids:
        for event in load_match(match_id):
            if event["type"]["name"] != "Pass" or event.get("position", {}).get("name") != GOALKEEPER:
                continue
            details = event["pass"]
            kind = pass_class(details["length"], details["height"]["name"])
            rows.append(
                {
                    "match_id": match_id,
                    "team": event["team"]["name"],
                    "player": event["player"]["name"],
                    "pass_type": details.get("type", {}).get("name", "Open play"),
                    "length": details["length"],
                    "pass_class": kind,
                    "long": kind == FIRST_PASS_CLASSES[1],
                    "complete": "outcome" not in details,
                }
            )
    return pd.DataFrame(rows)


def lane_check(match_ids: list[int] | None = None) -> pd.DataFrame:
    ids = match_ids if match_ids is not None else all_match_ids()
    rows = [
        {"position": e["position"]["name"], "y": e["location"][1]}
        for match_id in ids
        for e in load_match(match_id)
        if "location" in e and e.get("position", {}).get("name") in ("Left Back", "Right Back", "Left Wing", "Right Wing")
    ]
    return pd.DataFrame(rows).groupby("position")["y"].agg(["mean", "size"]).round(1)


def fine_group(position: str | None) -> str | None:
    if position is None or (isinstance(position, float) and pd.isna(position)):
        return None
    return next((group for key, group in FINE_POSITION_GROUPS if key in position), None)


def build_up_chains(possessions: pd.DataFrame) -> dict[tuple[int, int], list[dict]]:
    chains: dict[tuple[int, int], list[dict]] = {}
    for match_id, rows in possessions.groupby("match_id"):
        by_id = dict(split_possessions(load_match(match_id)))
        for possession in rows["possession"]:
            chains[(match_id, possession)] = by_id[possession]
    return chains


def pass_sequence(chain: list[dict], team: str, n_passes: int = SEQUENCE_PASSES) -> dict:
    receipts = recipient_positions(chain)
    passes = [e for e in chain if e["team"]["name"] == team and e["type"]["name"] == "Pass"][:n_passes]
    if not passes:
        return {}
    nodes = [fine_group(passes[0]["position"]["name"])]
    lanes = []
    for current in passes:
        lanes.append(lane_of(current["pass"]["end_location"][1]))
        if "outcome" in current["pass"]:
            nodes.append(INCOMPLETE_NODE)
            break
        nodes.append(fine_group(receipts.get(current["id"])) or NO_NODE)
    last_index = passes[len(nodes) - 2]["index"]
    carries = [
        e for e in chain
        if e["team"]["name"] == team and e["type"]["name"] == "Carry" and passes[0]["index"] < e["index"] < last_index
    ]
    return {
        "seq_nodes": nodes,
        "seq_lanes": lanes,
        "seq_n_passes": len(nodes) - 1,
        "seq_progressive_carry": any(is_progressive(c["location"][:2], c["carry"]["end_location"][:2]) for c in carries),
    }


def sequence_table(possessions: pd.DataFrame, chains: dict[tuple[int, int], list[dict]]) -> pd.DataFrame:
    data = short_or_long(possessions)
    data = data[data["first_pass_class"] == FIRST_PASS_CLASSES[0]]
    rows = []
    for _, row in data.iterrows():
        sequence = pass_sequence(chains[(row["match_id"], row["possession"])], row["team"])
        if not sequence:
            continue
        nodes = sequence["seq_nodes"]
        rows.append(
            {
                "match_id": row["match_id"],
                "possession": row["possession"],
                "team": row["team"],
                "pattern_2": " > ".join(nodes[:3]),
                "pattern_3": " > ".join(nodes[:4]),
                "lanes_3": " > ".join(lane or NO_NODE for lane in sequence["seq_lanes"]),
                "seq_n_passes": sequence["seq_n_passes"],
                "seq_progressive_carry": sequence["seq_progressive_carry"],
                "reached_final_third": row["reached_final_third"],
                "lost_own_third": row["lost_own_third"],
                "xg": row["xg"],
            }
        )
    return pd.DataFrame(rows)


def pattern_comparison(sequences: pd.DataFrame, column: str, top: int = 8, team: str = TEAM) -> pd.DataFrame:
    shares = pd.crosstab(sequences["team"], sequences[column], normalize="index") * 100
    england = sequences[sequences["team"] == team]
    patterns = england[column].value_counts().head(top).index
    rows = []
    for pattern in patterns:
        team_cell = england[england[column] == pattern]
        pooled = sequences[sequences[column] == pattern]
        rows.append(
            {
                "pattern": pattern,
                f"n_{team}": len(team_cell),
                f"pct_of_short_{team}": shares.loc[team, pattern],
                "pct_of_short_mean_per_team": shares[pattern].mean(),
                "rank_of_24": int(shares[pattern].rank(ascending=False, method="min")[team]),
                f"pct_reach_final_{team}": team_cell["reached_final_third"].mean() * 100,
                "pct_reach_final_all_pooled": pooled["reached_final_third"].mean() * 100,
                f"pct_lost_own_third_{team}": team_cell["lost_own_third"].mean() * 100,
                "pct_lost_own_third_all_pooled": pooled["lost_own_third"].mean() * 100,
                f"xg_per_build_up_{team}": team_cell["xg"].mean(),
                "xg_per_build_up_all_pooled": pooled["xg"].mean(),
                "n_all_pooled": len(pooled),
            }
        )
    return pd.DataFrame(rows).set_index("pattern")


def pattern_per_team(sequences: pd.DataFrame, column: str, patterns: list[str]) -> pd.DataFrame:
    shares = pd.crosstab(sequences["team"], sequences[column], normalize="index") * 100
    counts = sequences.groupby("team").size()
    table = shares.reindex(columns=patterns, fill_value=0.0).add_prefix("pct_pattern_")
    table.insert(0, "n", counts)
    return table.reset_index().assign(start_type="short_sequence", first_pass=column)


def losing_event(chain: list[dict], team: str) -> dict | None:
    own = [e for e in chain if e["team"]["name"] == team]
    candidates = [e for e in own if loss_how(e) not in (None, "foul")]
    if candidates:
        return candidates[-1]
    fouls = [e for e in own if loss_how(e) == "foul"]
    return fouls[-1] if fouls else None


def loss_how(event: dict) -> str | None:
    kind = event["type"]["name"]
    if kind == "Pass":
        return LOSING_PASS_OUTCOMES.get(pass_outcome_name(event))
    if kind == "Miscontrol":
        return "miscontrol"
    if kind == "Dispossessed":
        return "dispossessed"
    if kind == "Dribble":
        return None if event["dribble"].get("outcome", {}).get("name") == "Complete" else "dribble_lost"
    if kind == "Duel":
        return "duel_lost" if event["duel"]["type"]["name"] == "Aerial Lost" or "Lost" in event["duel"].get("outcome", {}).get("name", "") else None
    if kind == "Clearance":
        return "clearance"
    if kind == "Error":
        return "error"
    if kind == "Foul Committed":
        return "foul"
    return None


def loss_details(possessions: pd.DataFrame, chains: dict[tuple[int, int], list[dict]]) -> pd.DataFrame:
    losses = possessions[possessions["lost_own_third"]]
    rows = []
    for index, row in losses.iterrows():
        event = losing_event(chains[(row["match_id"], row["possession"])], row["team"])
        how = loss_how(event) if event is not None else "other"
        location = event.get("location", [np.nan, np.nan]) if event is not None else [np.nan, np.nan]
        rows.append(
            {
                "index": index,
                "loss_event_type": event["type"]["name"] if event is not None else None,
                "loss_how": how,
                "loss_player": event.get("player", {}).get("name") if event is not None else None,
                "loss_position": event.get("position", {}).get("name") if event is not None else None,
                "loss_x": location[0],
                "loss_y": location[1],
                "loss_minute": event["minute"] if event is not None else None,
            }
        )
    return losses.join(pd.DataFrame(rows).set_index("index"))


def loss_how_per_team(possessions: pd.DataFrame, details: pd.DataFrame) -> pd.DataFrame:
    counts = pd.crosstab(details["team"], details["loss_how"]).reindex(columns=list(LOSS_HOW), fill_value=0)
    build_ups = possessions.groupby("team").size()
    table = counts.reindex(build_ups.index, fill_value=0).div(build_ups, axis=0) * 100
    table = table.add_prefix("pct_lost_")
    table.insert(0, "n", build_ups)
    return table.reset_index().assign(start_type="loss_how", first_pass="all")


def stage_of(matches_file: Path = MATCHES_FILE) -> dict[int, str]:
    names = dict(STAGES)
    return {m["match_id"]: names.get(m["competition_stage"]["name"], KNOCKOUT) for m in json.loads(matches_file.read_text(encoding="utf-8"))}


def stage_metrics(data: pd.DataFrame, build_ups: int, team_possessions: int) -> dict:
    short = data[data["first_pass_class"] == FIRST_PASS_CLASSES[0]]
    lanes = short["first_pass_end_lane"].value_counts(normalize=True)
    return {
        "n": len(data),
        "n_build_ups": build_ups,
        "n_possessions": team_possessions,
        "pct_build_ups_of_possessions": build_ups / team_possessions * 100 if team_possessions else np.nan,
        "pct_long": data["first_pass_long"].astype(bool).mean() * 100 if len(data) else np.nan,
        **{f"pct_short_lane_{lane}": lanes.get(lane, 0.0) * 100 if len(short) else np.nan for lane in LANES},
        "pct_reach_final": data["reached_final_third"].mean() * 100 if len(data) else np.nan,
        "pct_lost_own_third": data["lost_own_third"].mean() * 100 if len(data) else np.nan,
        "xg_per_build_up": data["xg"].mean() if len(data) else np.nan,
    }


def split_by_stage(possessions: pd.DataFrame, periods: tuple[int, ...] | None = None) -> pd.DataFrame:
    stages = stage_of()
    all_build_ups = possessions.assign(stage=possessions["match_id"].map(stages))
    data = short_or_long(all_build_ups)
    stage_possessions = {
        stage: team_possession_counts([match_id for match_id, value in stages.items() if value == stage], periods) for stage in STAGE_LEVELS
    }
    rows = []
    for team in sorted(possessions["team"].unique()):
        for stage in STAGE_LEVELS:
            cell = data[(data["team"] == team) & (data["stage"] == stage)]
            if len(cell):
                build_ups = int(((all_build_ups["team"] == team) & (all_build_ups["stage"] == stage)).sum())
                rows.append({"team": team, "start_type": "stage", "first_pass": stage, **stage_metrics(cell, build_ups, int(stage_possessions[stage][team]))})
    return pd.DataFrame(rows)


def goal_distance_metres(point: list[float]) -> float:
    return float(np.hypot(GOAL_CENTRE[0] - point[0], GOAL_CENTRE[1] - point[1])) * METRES_PER_YARD


def is_progressive(start: list[float], end: list[float]) -> bool:
    gain = goal_distance_metres(start) - goal_distance_metres(end)
    start_own, end_own = start[0] < HALFWAY_X, end[0] < HALFWAY_X
    if start_own and end_own:
        return gain >= PROGRESSIVE_METRES["own"]
    if start_own != end_own:
        return gain >= PROGRESSIVE_METRES["different"]
    return gain >= PROGRESSIVE_METRES["opponent"]


def progressive_actions(possessions: pd.DataFrame, chains: dict[tuple[int, int], list[dict]]) -> pd.DataFrame:
    rows = []
    for _, row in possessions.iterrows():
        for event in chains[(row["match_id"], row["possession"])]:
            if event["team"]["name"] != row["team"] or event["type"]["name"] not in ("Pass", "Carry"):
                continue
            kind = event["type"]["name"]
            details = event["pass"] if kind == "Pass" else event["carry"]
            if kind == "Pass" and details.get("type", {}).get("name") == "Throw-in":
                continue
            if not is_progressive(event["location"][:2], details["end_location"][:2]):
                continue
            rows.append(
                {
                    "match_id": row["match_id"],
                    "possession": row["possession"],
                    "team": row["team"],
                    "player": event["player"]["name"],
                    "position": event["position"]["name"],
                    "group": fine_group(event["position"]["name"]),
                    "kind": "pass" if kind == "Pass" else "carry",
                    "complete": kind == "Carry" or "outcome" not in details,
                    "start_x": event["location"][0],
                }
            )
    return pd.DataFrame(rows)


def progression_group_per_team(progressive: pd.DataFrame) -> pd.DataFrame:
    counted = progressive[progressive["complete"]]
    shares = pd.crosstab(counted["team"], counted["group"], normalize="index").reindex(columns=list(FINE_GROUPS), fill_value=0) * 100
    table = shares.add_prefix("pct_share_")
    table.insert(0, "n", counted.groupby("team").size())
    return table.reset_index().assign(start_type="progression_group", first_pass="all")


def export(possessions: pd.DataFrame, out_dir: Path = PROCESSED_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "build_up_possessions.csv"
    possessions.to_csv(path, index=False)
    return path


def with_outcomes(possessions: pd.DataFrame) -> pd.DataFrame:
    chains = build_up_chains(possessions)
    details = loss_details(possessions, chains)
    progressive = progressive_actions(possessions, chains)
    counts = progressive[progressive["complete"]].groupby(["match_id", "possession", "kind"]).size().unstack(fill_value=0)
    counts = counts.rename(columns={"pass": "n_progressive_passes", "carry": "n_progressive_carries"})
    data = possessions.join(details[LOSS_COLUMNS]).merge(counts.reset_index(), on=["match_id", "possession"], how="left")
    columns = ["n_progressive_passes", "n_progressive_carries"]
    data[columns] = data[columns].fillna(0).astype(int)
    data["stage"] = data["match_id"].map(stage_of())
    return data


def cue_rows(setup: pd.DataFrame, team: str = TEAM) -> pd.DataFrame:
    data = setup.assign(
        outfield_own_third_bin=pd.cut(setup["frame_outfield_mates_own_third"], [-1, 2, 4, 99], labels=OWN_THIRD_BINS).astype(str)
    )
    rows = []
    for column, levels in (("mates_near_bin", SETUP_NEAR_BINS), ("outfield_own_third_bin", OWN_THIRD_BINS)):
        table = cue_table(data, column, levels, team)
        for level in levels:
            rows.append(
                {
                    "start_type": "goal_kick_frame",
                    "first_pass": f"{column}={level}",
                    "metric": "pct_long",
                    team: table.loc[level, ("pct_long", team)],
                    "mean_per_team": table.loc[level, ("pct_long", "All teams")],
                    "rank": np.nan,
                    "rank_of": 0,
                    "tournament_label": "All teams (pooled)",
                    f"n_{team}": int(table.loc[level, ("n", team)]),
                    "n_pooled": int(table.loc[level, ("n", "All teams")]),
                }
            )
    return pd.DataFrame(rows)


def long_rule_rows(first_passes: pd.DataFrame, team: str = TEAM) -> pd.DataFrame:
    rules = {"wyscout": first_passes["first_pass_long"], "opta": first_passes["first_pass_length"].map(is_long_opta).astype(bool)}
    rows = []
    for name, rule in rules.items():
        share = rule.groupby(first_passes["team"]).mean() * 100
        rows.append(
            {
                "start_type": "long_rule",
                "first_pass": name,
                "metric": "pct_long",
                team: share[team],
                "mean_per_team": share.mean(),
                "rank": int(share.rank(ascending=False, method="min")[team]),
                "rank_of": len(share),
                f"n_{team}": int((first_passes["team"] == team).sum()),
                "n_pooled": len(first_passes),
            }
        )
    return pd.DataFrame(rows)


def length_tables(possessions: pd.DataFrame) -> list[pd.DataFrame]:
    by_length = pd.concat([split_by_length(possessions, start) for start in ("all", *START_TYPES)])
    long_passes = pd.concat([long_pass_table(possessions, start) for start in ("all", *START_TYPES)])
    return [
        compare_teams(by_length, SPLIT_METRICS),
        compare_teams(long_passes, LONG_METRICS),
        compare_teams(split_short_by_lane(possessions), LANE_METRICS),
    ]


def regular_tables(possessions: pd.DataFrame) -> list[pd.DataFrame]:
    chains = build_up_chains(possessions)
    details = loss_details(possessions, chains)
    sequences = sequence_table(possessions, chains)
    patterns = list(pattern_comparison(sequences, "pattern_2").index)
    return [
        *length_tables(possessions),
        compare_teams(split_by_game_state(possessions), STATE_METRICS),
        compare_teams(split_by_stage(possessions, REGULAR_PERIODS), STAGE_METRICS),
        compare_teams(loss_how_per_team(possessions, details), tuple(f"pct_lost_{how}" for how in LOSS_HOW)),
        compare_teams(pattern_per_team(sequences, "pattern_2", patterns), tuple(f"pct_pattern_{name}" for name in patterns)),
        compare_teams(
            progression_group_per_team(progressive_actions(possessions, chains)),
            tuple(f"pct_share_{group}" for group in FINE_GROUPS),
        ),
        long_rule_rows(with_first_pass(possessions)),
        cue_rows(goal_kick_setup(possessions)),
    ]


def build_summary(possessions: pd.DataFrame) -> pd.DataFrame:
    regular = tidy_summary(regular_tables(possessions[possessions["period"].isin(REGULAR_PERIODS)]))
    extra = tidy_summary(length_tables(possessions[possessions["period"].isin(EXTRA_PERIODS)]))
    extra["rank"] = pd.NA
    return pd.concat([regular.assign(periods="regular"), extra.assign(periods="extra_time")], ignore_index=True)


if __name__ == "__main__":
    build_ups = build_possessions()
    print(export(with_outcomes(build_ups)))
    print(export_summary(build_summary(build_ups)))
