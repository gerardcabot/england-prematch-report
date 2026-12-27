import json
from functools import lru_cache
from math import comb

import pandas as pd

from build_up import FINAL_THIRD_X, HALFWAY_X, PROCESSED_DIR, load_match, timestamp_seconds
from download_data import MATCHES_FILE, RAW_DIR, all_match_ids
from england_positions import TEAM
from final_third_attack import assist_type_of, in_box, is_penalty, pass_type_name
from final_third_attack_360 import KEEPER_POSITION, triangle_contains
from match_timeline import clock_minutes, goal_events, state_of, tv_label
from possession_style_extras import LANE_EDGES_Y, LANES, LONG_POSSESSION_PASSES, lane_name
from set_piece_common import SET_PIECE_CAP
from set_pieces import phase_of, set_piece_kind

GOALS_FILE = PROCESSED_DIR / "goals_list.csv"
SHOTS_FILE = PROCESSED_DIR / "goals_shots.csv"
SEQUENCES_FILE = PROCESSED_DIR / "goals_sequences.csv"
SUMMARY_FILE = PROCESSED_DIR / "goals_summary.csv"
DEFINITIONS_FILE = PROCESSED_DIR / "goals_definitions.csv"

LEFT_WIDE = LANES[0]
RIGHT_WIDE = LANES[4]
INNER_LANES = LANES[1:4]
REGULAR_PERIODS = (1, 2)
LATE_MINUTE = 72
LAST_PASSES_DRAWN = 2
LOOSE_PASS_TYPES = ("Recovery", "Interception")
WON_OUTCOMES = ("Won", "Success", "Success In Play", "Success To Team")
WIDE_KINDS = ("Pass", "Carry", "Dribble", "Shot")
CONTROL_KINDS = ("Pass", "Carry", "Dribble", "Dispossessed", "Miscontrol")
SEQUENCE_KINDS = ("Pass", "Carry", "Dribble", "Shot")
SIDES = (("for", "team"), ("against", "opponent"))

COUNT_ONLY = "count_only"
BEFORE = "fixed_after_reading_goals_before_team_results"
AFTER = "found_after_looking"
PORTED = "written_for_this_module_after_looking"

ORIGINS = {
    "open_play": "None of the other origins.",
    "counter": "play_pattern is From Counter and the shot is not within the set-piece window.",
    "corner_14s": f"Shot in the phase of a corner, at most {SET_PIECE_CAP:.0f} s after it.",
    "free_kick_14s": f"Shot in the phase of a free kick, at most {SET_PIECE_CAP:.0f} s after it.",
    "throw_in_14s": f"Shot in the phase of a throw-in, at most {SET_PIECE_CAP:.0f} s after it.",
    "penalty": "Shot of type Penalty.",
}
BOX_BALL = "Last pass (complete or not, restarts included) or carry from outside to inside the box, in the possession of the shot, before the shot"
LAST_WIDE = f"Last pass, carry, dribble or shot made from a wide lane at x >= {HALFWAY_X:.0f} in the possession of the shot, before the shot"
LOOSE = (
    "The shooting team won the ball before the shot (or before the assist, if there is one) with a Ball Recovery, "
    "a won interception, duel or 50/50, or a pass of type Recovery or Interception, and nobody received a pass in between"
)
TRAITS = {
    "box_ball_wide_right": (BEFORE, f"{BOX_BALL}, starts in the right wide lane."),
    "box_ball_wide_left": (BEFORE, f"{BOX_BALL}, starts in the left wide lane."),
    "box_ball_half_or_centre": (BEFORE, f"{BOX_BALL}, starts in a half space or the centre."),
    "no_box_ball": (BEFORE, "No pass or carry into the box in the possession of the shot, before the shot."),
    "loose_or_regain": (BEFORE, f"{LOOSE}."),
    "set_piece_14s": (BEFORE, f"Shot in the phase of a corner, free kick or throw-in, at most {SET_PIECE_CAP:.0f} s after it."),
    "from_counter": (BEFORE, "play_pattern is From Counter."),
    "long_possession": (BEFORE, f"The shooting team attempted {LONG_POSSESSION_PASSES} passes or more in the possession, before the shot."),
    "outside_box": (BEFORE, "Shot taken outside the box."),
    "first_time": (BEFORE, "Shot flagged first_time by StatsBomb."),
    "header": (BEFORE, "Shot with the head."),
    "clear_shot": (BEFORE, "No outfield defender inside the triangle between the ball and the posts in the shot freeze frame. The goalkeeper is not counted."),
    "cross_assist": (BEFORE, "The key pass is a cross and not a cut-back."),
    "cut_back_assist": (BEFORE, "The key pass is a cut-back."),
    "through_ball_assist": (BEFORE, "The key pass is a through ball."),
    "last_wide_right": (AFTER, f"{LAST_WIDE}, is on the right."),
    "last_wide_left": (AFTER, f"{LAST_WIDE}, is on the left."),
    "last_wide_none": (AFTER, f"No pass, carry, dribble or shot from a wide lane at x >= {HALFWAY_X:.0f} in the possession of the shot, before the shot."),
    "loss_near_own_goal": (
        PORTED,
        f"{LOOSE}; the ball was won at x >= {FINAL_THIRD_X:.0f} (own third of the team that lost it), "
        f"and that team made the last action on the ball before it ({', '.join(CONTROL_KINDS)} or a received pass; clearances, blocks and saves do not count).",
    ),
}
GOAL_COUNTS = {
    "goals": (COUNT_ONLY, "Goals, penalties and own goals included, shoot-outs excluded."),
    "own_goals": (COUNT_ONLY, "Own goals counted for the side, shoot-outs excluded."),
    "goals_when_losing": (AFTER, "Goals scored when the scoring team was behind, penalties included."),
    "goals_when_drawing": (AFTER, "Goals scored when the score was level, penalties included."),
    "goals_when_winning": (AFTER, "Goals scored when the scoring team was ahead, penalties included."),
    f"goals_from_minute_{LATE_MINUTE}": (AFTER, f"Goals scored from match minute {LATE_MINUTE}, extra time and penalties included."),
}
SHOT_COUNTS = {
    "non_penalty_shots": "Shots that are not penalties, extra time included, shoot-outs excluded.",
    "non_penalty_shots_regular_time": "Shots that are not penalties, periods 1 and 2.",
    "non_penalty_shots_extra_time": "Shots that are not penalties, periods 3 and 4.",
    "penalties": "Penalties, shoot-outs excluded.",
}
LIST_COLUMNS = [
    "side",
    "goal_number",
    "match_id",
    "date",
    "rival",
    "team",
    "period",
    "minute",
    "second",
    "clock",
    "minute_label",
    "england_goals_before",
    "rival_goals_before",
    "scorer_state",
    "player",
    "assister",
    "penalty",
    "xg",
    "x",
    "y",
    "body_part",
    "technique",
    "play_pattern",
    "origin",
    "seconds_after_set_piece",
    "possession",
    "start_event",
    "start_x",
    "start_y",
    "start_lane",
    "seconds_in_possession",
    "passes_attempted",
    "passes_completed",
    "assist_type",
    "assist_lane",
    "box_ball_lane",
    "box_ball_player",
    "last_wide_lane",
    "gain_kind",
    "gain_player",
    "gain_x",
    "gain_y",
    "lost_by",
    "defenders_in_triangle",
    "keeper_in_triangle",
    *TRAITS,
    "event_id",
]
SHOT_COLUMNS = [
    "side",
    "match_id",
    "date",
    "rival",
    "team",
    "period",
    "minute",
    "second",
    "clock",
    "player",
    "x",
    "y",
    "end_x",
    "end_y",
    "xg",
    "outcome",
    "goal",
    "body_part",
    "play_pattern",
    "origin",
    "passes_attempted",
    "passes_completed",
    "box_ball_lane",
    "last_wide_lane",
    "defenders_in_triangle",
    *TRAITS,
    "event_id",
]


@lru_cache(maxsize=1)
def player_names() -> dict[str, str]:
    names: dict[str, str] = {}
    for match_id in all_match_ids():
        for team in json.loads((RAW_DIR / "lineups" / f"{match_id}.json").read_text(encoding="utf-8")):
            names |= {p["player_name"]: p["player_nickname"] or p["player_name"] for p in team["lineup"]}
    return names


def short_name(event: dict | None) -> str | None:
    if event is None or "player" not in event:
        return None
    full_name = event["player"]["name"]
    return " ".join(player_names().get(full_name, full_name).split()[1:]) or full_name


def lane_of(event: dict | None) -> str | None:
    return None if event is None or "location" not in event else lane_name(event["location"][1])


def coordinate(event: dict | None, axis: int) -> float | None:
    return None if event is None or "location" not in event else event["location"][axis]


def is_loose_gain(event: dict) -> bool:
    kind = event["type"]["name"]
    if kind == "Ball Recovery":
        return not event.get("ball_recovery", {}).get("recovery_failure", False)
    if kind == "Interception":
        return event["interception"]["outcome"]["name"] in WON_OUTCOMES
    if kind == "Duel":
        return event["duel"].get("outcome", {}).get("name") in WON_OUTCOMES
    if kind == "50/50":
        return event["50_50"]["outcome"]["name"] in WON_OUTCOMES
    return kind == "Pass" and pass_type_name(event["pass"]) in LOOSE_PASS_TYPES


def is_received_pass(event: dict) -> bool:
    return event["type"]["name"] == "Ball Receipt*" and "outcome" not in event.get("ball_receipt", {})


def loose_gain_before(own: list[dict], shot: dict, key_pass: dict | None) -> dict | None:
    limit = shot["index"] if key_pass is None else key_pass["index"]
    gains = [e for e in own if e["index"] <= limit and (is_loose_gain(e) or is_received_pass(e))]
    return gains[-1] if gains and is_loose_gain(gains[-1]) else None


def controlled_loss_before(events: list[dict], gain: dict | None) -> dict | None:
    if gain is None:
        return None
    earlier = [
        e
        for e in events
        if e["period"] == gain["period"]
        and e["index"] < gain["index"]
        and (e["type"]["name"] in CONTROL_KINDS or is_received_pass(e))
    ]
    return earlier[-1] if earlier and earlier[-1]["team"]["name"] != gain["team"]["name"] else None


def move_end(event: dict) -> list[float] | None:
    kind = event["type"]["name"].lower()
    return event[kind]["end_location"][:2] if kind in ("pass", "carry") else None


def last_box_ball(own: list[dict], shot: dict) -> dict | None:
    moves = [e for e in own if e["index"] < shot["index"] and move_end(e) is not None]
    entries = [e for e in moves if not in_box(e["location"][:2]) and in_box(move_end(e))]
    return entries[-1] if entries else None


def last_wide_lane(own: list[dict], shot: dict) -> str | None:
    lanes = [
        lane_of(e)
        for e in own
        if e["index"] < shot["index"] and e["type"]["name"] in WIDE_KINDS and e["location"][0] >= HALFWAY_X
    ]
    wide = [lane for lane in lanes if lane in (LEFT_WIDE, RIGHT_WIDE)]
    return wide[-1] if wide else None


def set_piece_shots(events: list[dict]) -> dict[str, tuple[str, float]]:
    found: dict[str, tuple[str, float]] = {}
    for position, event in enumerate(events):
        kind = set_piece_kind(event)
        if kind is None:
            continue
        for shot in phase_of(events, position)[2]:
            seconds = timestamp_seconds(shot) - timestamp_seconds(event)
            if seconds <= SET_PIECE_CAP:
                found[shot["id"]] = (kind, seconds)
    return found


def origin_of(shot: dict, set_pieces: dict[str, tuple[str, float]]) -> str:
    if is_penalty(shot):
        return "penalty"
    if shot["id"] in set_pieces:
        return f"{set_pieces[shot['id']][0]}_14s"
    return "counter" if shot["play_pattern"]["name"] == "From Counter" else "open_play"


def freeze_fields(shot: dict) -> dict[str, int | bool | None]:
    frame = shot["shot"].get("freeze_frame")
    if frame is None or is_penalty(shot):
        return {"defenders_in_triangle": None, "keeper_in_triangle": None}
    apex = tuple(shot["location"][:2])
    inside = [
        (p["position"]["name"] == KEEPER_POSITION, triangle_contains(tuple(p["location"][:2]), apex))
        for p in frame
        if not p["teammate"]
    ]
    keepers = [value for is_keeper, value in inside if is_keeper]
    return {
        "defenders_in_triangle": sum(value for is_keeper, value in inside if not is_keeper),
        "keeper_in_triangle": keepers[0] if keepers else None,
    }


def possession_chain(events: list[dict], shot: dict) -> list[dict]:
    return [
        e
        for e in events
        if e["period"] == shot["period"] and e["possession"] == shot["possession"] and e["index"] <= shot["index"]
    ]


def shot_record(
    match: dict, events: list[dict], shot: dict, set_pieces: dict[str, tuple[str, float]], goals: list[dict]
) -> dict:
    team = shot["team"]["name"]
    teams = teams_of(match)
    details = shot["shot"]
    penalty = is_penalty(shot)
    chain = possession_chain(events, shot)
    own = [e for e in chain if e["team"]["name"] == team]
    passes = [e for e in own if e["type"]["name"] == "Pass"]
    key_pass = next((e for e in events if e["id"] == details.get("key_pass_id")), None)
    gain = None if penalty else loose_gain_before(own, shot, key_pass)
    loss = controlled_loss_before(events, gain)
    box_ball = None if penalty else last_box_ball(own, shot)
    box_lane = lane_of(box_ball)
    wide_lane = None if penalty else last_wide_lane(own, shot)
    scored = [g for g in goals if g["index"] < shot["index"]]
    england_before = sum(g["owner"] == "england" for g in scored)
    rival_before = len(scored) - england_before
    lead = england_before - rival_before if team == TEAM else rival_before - england_before
    frame = freeze_fields(shot)
    assist = assist_type_of(key_pass["pass"]) if key_pass else "none"
    return {
        "match_id": match["match_id"],
        "date": match["match_date"],
        "team": team,
        "opponent": teams[1] if team == teams[0] else teams[0],
        "period": shot["period"],
        "minute": shot["minute"],
        "second": shot["second"],
        "clock": f"{shot['minute']}:{shot['second']:02d}",
        "minute_label": tv_label(shot["period"], clock_minutes(shot)),
        "index": shot["index"],
        "event_id": shot["id"],
        "england_goals_before": england_before,
        "rival_goals_before": rival_before,
        "scorer_state": state_of(lead),
        "player": short_name(shot),
        "assister": short_name(key_pass),
        "x": shot["location"][0],
        "y": shot["location"][1],
        "end_x": details["end_location"][0],
        "end_y": details["end_location"][1],
        "xg": details["statsbomb_xg"],
        "outcome": details["outcome"]["name"],
        "goal": details["outcome"]["name"] == "Goal",
        "penalty": penalty,
        "body_part": details["body_part"]["name"],
        "technique": details["technique"]["name"],
        "play_pattern": shot["play_pattern"]["name"],
        "origin": origin_of(shot, set_pieces),
        "seconds_after_set_piece": set_pieces.get(shot["id"], (None, None))[1],
        "possession": shot["possession"],
        "start_event": pass_type_name(chain[0].get("pass", {})) or chain[0]["type"]["name"],
        "start_x": coordinate(chain[0], 0),
        "start_y": coordinate(chain[0], 1),
        "start_lane": lane_of(chain[0]),
        "seconds_in_possession": round(timestamp_seconds(shot) - timestamp_seconds(chain[0]), 1),
        "passes_attempted": len(passes),
        "passes_completed": sum("outcome" not in e["pass"] for e in passes),
        "assist_type": assist,
        "assist_lane": lane_of(key_pass),
        "box_ball_lane": box_lane,
        "box_ball_player": short_name(box_ball),
        "last_wide_lane": wide_lane,
        "gain_kind": gain["type"]["name"] if gain else None,
        "gain_player": short_name(gain),
        "gain_x": coordinate(gain, 0),
        "gain_y": coordinate(gain, 1),
        "lost_by": short_name(loss),
        **frame,
        "box_ball_wide_right": box_lane == RIGHT_WIDE,
        "box_ball_wide_left": box_lane == LEFT_WIDE,
        "box_ball_half_or_centre": box_lane in INNER_LANES,
        "no_box_ball": box_lane is None,
        "loose_or_regain": gain is not None,
        "set_piece_14s": shot["id"] in set_pieces,
        "from_counter": shot["play_pattern"]["name"] == "From Counter",
        "long_possession": len(passes) >= LONG_POSSESSION_PASSES,
        "outside_box": not in_box(shot["location"]),
        "first_time": bool(details.get("first_time", False)),
        "header": details["body_part"]["name"] == "Head",
        "clear_shot": frame["defenders_in_triangle"] == 0,
        "cross_assist": assist == "cross",
        "cut_back_assist": assist == "cut_back",
        "through_ball_assist": assist == "through_ball",
        "last_wide_right": wide_lane == RIGHT_WIDE,
        "last_wide_left": wide_lane == LEFT_WIDE,
        "last_wide_none": wide_lane is None,
        "loss_near_own_goal": loss is not None and gain["location"][0] >= FINAL_THIRD_X,
    }


def teams_of(match: dict) -> tuple[str, str]:
    return match["home_team"]["home_team_name"], match["away_team"]["away_team_name"]


def match_minutes(events: list[dict]) -> float:
    ends = [e for e in events if e["type"]["name"] == "Half End"]
    return sum(max(timestamp_seconds(e) for e in ends if e["period"] == p) for p in {e["period"] for e in ends}) / 60


def build_shots() -> tuple[pd.DataFrame, pd.Series, dict[str, int]]:
    matches = {m["match_id"]: m for m in json.loads(MATCHES_FILE.read_text(encoding="utf-8"))}
    rows: list[dict] = []
    minutes: list[dict] = []
    own_goals = {"for": 0, "against": 0}
    for match_id in all_match_ids():
        events, match = load_match(match_id), matches[match_id]
        set_pieces, goals = set_piece_shots(events), goal_events(events)
        rows += [shot_record(match, events, e, set_pieces, goals) for e in events if e["type"]["name"] == "Shot"]
        minutes += [{"team": team, "minutes": match_minutes(events)} for team in teams_of(match)]
        if TEAM in teams_of(match):
            for event in events:
                if event["type"]["name"] == "Own Goal For":
                    own_goals["for" if event["team"]["name"] == TEAM else "against"] += 1
    return pd.DataFrame(rows), pd.DataFrame(minutes).groupby("team")["minutes"].sum(), own_goals


def england_shots(shots: pd.DataFrame) -> pd.DataFrame:
    england = shots[(shots["team"] == TEAM) | (shots["opponent"] == TEAM)].copy()
    england["side"] = england["team"].eq(TEAM).map({True: "for", False: "against"})
    england["rival"] = england["opponent"].where(england["team"].eq(TEAM), england["team"])
    return england.sort_values(["side", "date", "index"], ascending=[False, True, True], ignore_index=True)


def goal_list(england: pd.DataFrame) -> pd.DataFrame:
    goals = england[england["goal"]].copy()
    goals["goal_number"] = goals.groupby("side").cumcount() + 1
    applies = ~goals["penalty"]
    for column in ("passes_attempted", "passes_completed", "defenders_in_triangle"):
        goals[column] = goals[column].astype("Int64").where(applies)
    for column in TRAITS:
        goals[column] = goals[column].astype("boolean").where(applies)
    return goals[LIST_COLUMNS]


def goal_sequences(goals: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for goal in goals.itertuples():
        events = load_match(goal.match_id)
        shot = next(e for e in events if e["id"] == goal.event_id)
        path = [
            e
            for e in possession_chain(events, shot)
            if e["team"]["name"] == goal.team and e["type"]["name"] in SEQUENCE_KINDS
        ]
        if goal.penalty:
            path = [shot]
        passes = [e["index"] for e in path if e["type"]["name"] == "Pass"][-LAST_PASSES_DRAWN:]
        drawn_from = passes[0] if passes else shot["index"]
        for step, event in enumerate(path, start=1):
            kind = event["type"]["name"].lower()
            end = event[kind].get("end_location", event["location"])
            rows.append(
                {
                    "side": goal.side,
                    "goal_number": goal.goal_number,
                    "goal_event_id": goal.event_id,
                    "match_id": goal.match_id,
                    "rival": goal.rival,
                    "scorer": goal.player,
                    "step": step,
                    "steps_to_goal": len(path) - step,
                    "seconds_to_goal": round(timestamp_seconds(shot) - timestamp_seconds(event), 1),
                    "kind": kind,
                    "player": short_name(event),
                    "x": event["location"][0],
                    "y": event["location"][1],
                    "end_x": end[0],
                    "end_y": end[1],
                    "outcome": event[kind].get("outcome", {}).get("name", "Complete"),
                    "from_last_two_passes": event["index"] >= drawn_from,
                    "event_id": event["id"],
                }
            )
    return pd.DataFrame(rows)


def compare(values: pd.Series) -> dict[str, float | int]:
    others = values.drop(TEAM)
    return {
        "value": values[TEAM],
        "others_mean": others.mean(),
        "others_min": others.min(),
        "others_max": others.max(),
        "n_others": len(others),
        "rank_high": int(values.rank(ascending=False, method="min")[TEAM]),
    }


def tail_probability(population: int, tagged: int, drawn: int, hits: int) -> float:
    ways = sum(comb(tagged, k) * comb(population - tagged, drawn - k) for k in range(hits, min(tagged, drawn) + 1))
    return ways / comb(population, drawn)


def shot_totals(cell: pd.DataFrame) -> dict[str, float | int]:
    return {
        "goals": int(cell["goal"].sum()),
        "goal_matches": int(cell.loc[cell["goal"], "match_id"].nunique()),
        "shots": len(cell),
        "xg": cell["xg"].sum(),
        "shot_matches": int(cell["match_id"].nunique()),
    }


def total_rows(england: pd.DataFrame, own_goals: dict[str, int]) -> list[dict]:
    rows = []
    for side, _ in SIDES:
        cell = england[england["side"] == side]
        goals, open_shots = cell[cell["goal"]], cell[~cell["penalty"]]
        regular = open_shots["period"].isin(REGULAR_PERIODS)
        scored = len(goals) + own_goals[side]
        values = {
            "goals": scored,
            "own_goals": own_goals[side],
            **{f"goals_when_{state}": int((goals["scorer_state"] == state).sum()) for state in ("losing", "drawing", "winning")},
            f"goals_from_minute_{LATE_MINUTE}": int((goals["minute"] >= LATE_MINUTE).sum()),
        }
        rows += [
            {"block": "goals", "count_id": key, "side": side, "metric": "goals", "value": value, "goals": value, "goals_of": scored}
            for key, value in values.items()
        ]
        cells = {
            "non_penalty_shots": open_shots,
            "non_penalty_shots_regular_time": open_shots[regular],
            "non_penalty_shots_extra_time": open_shots[~regular],
            "penalties": cell[cell["penalty"]],
        }
        rows += [
            {"block": "shots", "count_id": key, "side": side, "metric": "shots", "value": len(part), **shot_totals(part)}
            for key, part in cells.items()
        ]
    return rows


def trait_rows(shots: pd.DataFrame) -> list[dict]:
    rows = []
    open_shots = shots[~shots["penalty"]]
    for side, column in SIDES:
        england = open_shots[open_shots[column] == TEAM]
        goals = int(england["goal"].sum())
        for trait in TRAITS:
            comparison = compare(open_shots.groupby(column)[trait].mean())
            per_match = england.groupby("match_id")[trait].mean()
            tagged = shot_totals(england[england[trait]])
            rows.append(
                {
                    "block": "trait",
                    "count_id": trait,
                    "side": side,
                    "metric": "share_of_non_penalty_shots",
                    **comparison,
                    **tagged,
                    "goals_of": goals,
                    "shots_of": len(england),
                    "matches_above_others_mean": int((per_match > comparison["others_mean"]).sum()),
                    "matches_played": len(per_match),
                    "chance_of_goals_from_own_shots": tail_probability(len(england), tagged["shots"], goals, tagged["goals"]),
                }
            )
    return rows


def origin_rows(shots: pd.DataFrame, minutes: pd.Series) -> list[dict]:
    rows = []
    for side, column in SIDES:
        for origin in ORIGINS:
            cell = shots[shots["origin"] == origin]
            xg = cell.groupby(column)["xg"].sum().reindex(minutes.index, fill_value=0.0)
            count = cell.groupby(column).size().reindex(minutes.index, fill_value=0)
            england = shot_totals(cell[cell[column] == TEAM])
            for metric, total in (("xg_per_90", xg), ("shots_per_90", count)):
                rows.append(
                    {
                        "block": "origin",
                        "count_id": f"origin_{origin}",
                        "side": side,
                        "metric": metric,
                        **compare(90 * total / minutes),
                        **england,
                    }
                )
    return rows


def definitions_table() -> pd.DataFrame:
    counts = {key: ("goals", *entry) for key, entry in GOAL_COUNTS.items()}
    counts |= {key: ("shots", COUNT_ONLY, text) for key, text in SHOT_COUNTS.items()}
    counts |= {key: ("trait", timing, f"{text} Non-penalty shots only.") for key, (timing, text) in TRAITS.items()}
    counts |= {f"origin_{key}": ("origin", BEFORE if key != "penalty" else COUNT_ONLY, text) for key, text in ORIGINS.items()}
    rows = [
        {"count_id": key, "block": block, "rule_timing": timing, "found_after_looking": timing in (AFTER, PORTED), "definition": text}
        for key, (block, timing, text) in counts.items()
    ]
    edges = " / ".join(f"{edge:.0f}" for edge in LANE_EDGES_Y)
    notes = {
        "column_scope": "England's 7 matches, periods 1 to 4. Other teams: all their matches, periods 1 to 4, not adjusted for opponent.",
        "column_coordinates": "StatsBomb pitch, 120 x 80 yards. The team that shoots always attacks towards x = 120, also in the shots and goals against England.",
        "column_lane": f"Lanes split at y = {edges}, from the left to the right of the team that shoots: {', '.join(LANES)}.",
        "column_passes_attempted": "Passes attempted by the shooting team in the possession before the shot. Empty for penalties in goals_list.csv.",
        "column_others_mean": "Mean of the values of the other 23 teams. For side = against, the values of the shots each team faced.",
        "column_rank_high": "Rank among the 24 teams, 1 = highest value.",
        "column_matches_above_others_mean": "England matches with a share above others_mean.",
        "column_chance_of_goals_from_own_shots": "Probability of this many goals or more with the trait if the goals fell at random among the side's own non-penalty shots (hypergeometric). Not corrected for the number of traits, and the goals were read before the traits were written.",
        "column_from_last_two_passes": f"In goals_sequences.csv: events from the last {LAST_PASSES_DRAWN} passes of the possession to the goal.",
        "column_lost_by": "Player of the other team who made the last action on the ball before the gain. Empty if there was no controlled loss.",
    }
    rows += [
        {"count_id": key, "block": "column", "rule_timing": None, "found_after_looking": None, "definition": text}
        for key, text in notes.items()
    ]
    return pd.DataFrame(rows)


def summary_table(shots: pd.DataFrame, england: pd.DataFrame, minutes: pd.Series, own_goals: dict[str, int]) -> pd.DataFrame:
    table = pd.DataFrame(total_rows(england, own_goals) + trait_rows(shots) + origin_rows(shots, minutes))
    timing = definitions_table()[["count_id", "rule_timing", "found_after_looking"]]
    table = table.merge(timing, on="count_id", how="left", validate="many_to_one")
    for column in table.columns.intersection(
        ["goals", "goals_of", "goal_matches", "shots", "shots_of", "shot_matches", "n_others", "rank_high", "matches_above_others_mean", "matches_played"]
    ):
        table[column] = table[column].astype("Int64")
    return table


def main() -> None:
    shots, minutes, own_goals = build_shots()
    england = england_shots(shots)
    goals = goal_list(england)
    summary = summary_table(shots, england, minutes, own_goals)
    goals.to_csv(GOALS_FILE, index=False)
    england.loc[~england["penalty"], SHOT_COLUMNS].to_csv(SHOTS_FILE, index=False)
    goal_sequences(goals).to_csv(SEQUENCES_FILE, index=False)
    summary.to_csv(SUMMARY_FILE, index=False)
    definitions_table().to_csv(DEFINITIONS_FILE, index=False)
    print(summary[["count_id", "side", "metric", "value", "goals", "goals_of", "shots", "xg", "others_mean", "rank_high"]].to_string())


if __name__ == "__main__":
    main()
