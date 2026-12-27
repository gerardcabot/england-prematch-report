from typing import Callable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mplsoccer import VerticalPitch

from attacking_transition import OTHER_PLAY_PATTERN, match_labels, match_parts
from build_up import BOX_X, FINAL_THIRD_X, PROCESSED_DIR, load_frames, load_match, match_teams, stage_of
from central_circulation_360 import (
    BETWEEN_MAIN_MIN,
    BETWEEN_SENS_MIN,
    COVERAGE_MIN_SHARE,
    NEIGHBOUR_RADIUS,
    RECEIPT_X_RANGE,
    disc_points,
    neighbours_ahead_behind,
    related_pass,
    visible_share,
)
from defensive_block import (
    MIN_SHOW_MINUTES,
    SET_PIECE_PATTERNS,
    build_consistency,
    is_tackle,
    split_specs,
    total_rows,
)
from download_data import all_match_ids
from england_positions import TEAM, surname
from final_third_attack import (
    ASSIST_TYPES,
    HEAD,
    FOOT_PARTS,
    assist_type_of,
    in_box,
    is_penalty,
    pass_type_name,
)
from final_third_attack_360 import KEEPER_POSITION, frame_has_valid_perspective, triangle_contains
from match_timeline import goal_diff_before, goal_events, state_of
from possession_style import (
    REGULAR_PERIODS,
    RESTART_PASS_TYPES,
    add_reference,
    controlled_point,
    is_restart_pass,
    state_minutes,
)
from possession_style_extras import LANE_EDGES_Y

SUMMARY_FILE = PROCESSED_DIR / "defensive_final_third_summary.csv"
CONSISTENCY_FILE = PROCESSED_DIR / "defensive_final_third_consistency.csv"
ADJUSTED_FILE = PROCESSED_DIR / "defensive_final_third_opponent_adjusted.csv"
ENGLAND_FILE = PROCESSED_DIR / "defensive_final_third_england_events.csv"
DUELS_FILE = PROCESSED_DIR / "defensive_final_third_england_duels.csv"
COVERAGE_FILE = PROCESSED_DIR / "defensive_final_third_360_coverage.csv"
RECEIPTS_FILE = PROCESSED_DIR / "defensive_final_third_360_receipts.csv"
CHECKS_DIR = PROCESSED_DIR.parent.parent / "output" / "checks"
ENTRIES_CHART = CHECKS_DIR / "defensive_final_third_box_entries_by_lane.png"
SHOTS_CHART = CHECKS_DIR / "defensive_final_third_shots_conceded.png"

PITCH_LENGTH = 120.0
PITCH_WIDTH = 80.0
LANES = ("left_wing", "left_half_space", "centre", "right_half_space", "right_wing")
SIDES = ("left", "centre", "right")
SIDE_OF_LANE = dict(zip(LANES, ("left", "left", "centre", "right", "right")))
ZONES: dict[str, Callable[[list[float]], bool]] = {
    "f3": lambda p: p[0] >= FINAL_THIRD_X,
    "box": in_box,
}
METHODS = ("pass", "cross", "carry", "dribble")
KEY_PASS_DEPTHS = ("before_final_third", "final_third", "box")
WITH_SET = "__with_set_pieces"
EXCLUDED_PATTERNS = SET_PIECE_PATTERNS | {OTHER_PLAY_PATTERN}
COVERAGE_CUTS = (("", COVERAGE_MIN_SHARE), ("_cov90", 0.9))


def defending_y(y: float) -> float:
    return PITCH_WIDTH - y


def lane_of(y: float) -> str:
    return LANES[sum(defending_y(y) >= edge for edge in LANE_EDGES_Y)]


def key_pass_depth(point: list[float]) -> str:
    if in_box(point):
        return KEY_PASS_DEPTHS[2]
    return KEY_PASS_DEPTHS[1] if point[0] >= FINAL_THIRD_X else KEY_PASS_DEPTHS[0]


def related_defenders(event: dict, by_id: dict[str, dict], defending: str) -> str:
    found = []
    for related in event.get("related_events", []):
        other = by_id.get(related)
        if other is not None and other["team"]["name"] == defending and "player" in other:
            found.append(f"{surname(other['player']['name'])} ({other['type']['name']})")
    return "; ".join(found)


def shot_fields(event: dict, by_id: dict[str, dict]) -> dict:
    details = event["shot"]
    x, y = event["location"][:2]
    frame = details.get("freeze_frame")
    defenders = np.nan
    if frame is not None:
        defenders = sum(
            triangle_contains(tuple(p["location"][:2]), (x, y))
            for p in frame
            if not p["teammate"] and p["position"]["name"] != KEEPER_POSITION
        )
    key_pass = by_id.get(details.get("key_pass_id"))
    row = {
        "x": x,
        "y": y,
        "lane": lane_of(y),
        "xg": details["statsbomb_xg"],
        "goal": details["outcome"]["name"] == "Goal",
        "inside_box": in_box([x, y]),
        "head": details["body_part"]["name"] == HEAD,
        "foot": details["body_part"]["name"] in FOOT_PARTS,
        "defenders_in_triangle": defenders,
        "assist_type": "none",
        "key_pass_depth": None,
        "key_pass_lane": None,
        "key_pass_x": np.nan,
        "key_pass_y": np.nan,
    }
    if key_pass is not None:
        start = key_pass["location"][:2]
        row.update(
            {
                "assist_type": assist_type_of(key_pass["pass"]),
                "key_pass_depth": key_pass_depth(start),
                "key_pass_lane": lane_of(start[1]),
                "key_pass_x": start[0],
                "key_pass_y": start[1],
            }
        )
    return row


def match_tables(match_id: int, events: list[dict], opponent_of: dict[str, str], stage: str) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {k: [] for k in ("poss", "entries", "shots", "passes", "duels")}
    by_id = {e["id"]: e for e in events}
    goals = {team: goal_events(events, team) for team in opponent_of}

    def keys(defending: str, event: dict) -> dict:
        return {
            "match_id": match_id,
            "team": defending,
            "opponent": opponent_of[defending],
            "stage": stage,
            "period": event["period"],
            "index": event["index"],
            "minute": event["minute"],
            "game_state": state_of(goal_diff_before(goals[defending], event["index"])),
            "set_piece": event["play_pattern"]["name"] in EXCLUDED_PATTERNS,
            "play_pattern": event["play_pattern"]["name"],
            "possession": event["possession"],
        }

    for part in match_parts(events):
        defending = opponent_of[part["owner"]]
        out["poss"].append(keys(defending, part["ordered"][0]))
        shots = [
            e for e in part["owner_events"] if e["type"]["name"] == "Shot" and not is_penalty(e)
        ]
        last_point: list[float] | None = None
        for event in part["owner_events"]:
            kind = event["type"]["name"]
            method = start = end = None
            if kind == "Pass":
                details = event["pass"]
                restart = pass_type_name(details) in RESTART_PASS_TYPES
                start_point, end_point = event["location"][:2], details["end_location"][:2]
                if "outcome" not in details and not restart:
                    method = "cross" if details.get("cross") else "pass"
                    start, end = start_point, end_point
                if not restart and start_point[0] >= FINAL_THIRD_X:
                    out["passes"].append(
                        {
                            **keys(defending, event),
                            "player": event["player"]["name"],
                            "x": start_point[0],
                            "y": start_point[1],
                            "lane": lane_of(start_point[1]),
                            "cross": bool(details.get("cross", False)),
                            "completed": "outcome" not in details,
                            "shot_after": any(s["index"] > event["index"] for s in shots),
                        }
                    )
            elif kind == "Carry":
                method, start, end = "carry", event["location"][:2], event["carry"]["end_location"][:2]
            elif kind == "Dribble" and event["dribble"]["outcome"]["name"] == "Complete":
                method, start, end = "dribble", last_point, event["location"][:2]
            if method is not None and start is not None:
                for zone, inside in ZONES.items():
                    if not inside(start) and inside(end):
                        after = [s["shot"]["statsbomb_xg"] for s in shots if s["index"] > event["index"]]
                        out["entries"].append(
                            {
                                **keys(defending, event),
                                "zone": zone,
                                "method": method,
                                "player": event["player"]["name"],
                                "x": start[0],
                                "y": start[1],
                                "end_x": end[0],
                                "end_y": end[1],
                                "lane": lane_of(start[1]),
                                "end_lane": lane_of(end[1]),
                                "shot_after": bool(after),
                                "xg_after": float(sum(after)),
                                "related_defenders": related_defenders(event, by_id, defending),
                            }
                        )
            point = controlled_point(event)
            if point is not None:
                last_point = point

    for event in events:
        kind = event["type"]["name"]
        if kind == "Shot" and not is_penalty(event):
            defending = opponent_of[event["team"]["name"]]
            out["shots"].append(
                {**keys(defending, event), "player": event["player"]["name"], **shot_fields(event, by_id)}
            )
        if kind == "Dribbled Past" or is_tackle(event):
            defending = event["team"]["name"]
            y = event["location"][1]
            out["duels"].append(
                {
                    **keys(defending, event),
                    "set_piece": event["play_pattern"]["name"] in EXCLUDED_PATTERNS
                    and event["possession_team"]["name"] != defending,
                    "player": event["player"]["name"],
                    "x": event["location"][0],
                    "y": y,
                    "own_third": event["location"][0] < PITCH_LENGTH - FINAL_THIRD_X,
                    "side": "left" if y < LANE_EDGES_Y[1] else "right" if y >= LANE_EDGES_Y[2] else "centre",
                    "tackle": kind == "Duel",
                }
            )
    return out


def build_tables() -> dict[str, pd.DataFrame]:
    teams = match_teams()
    stages = stage_of()
    collected: dict[str, list[dict]] = {k: [] for k in ("poss", "entries", "shots", "passes", "duels", "minutes")}
    for match_id in all_match_ids():
        events = load_match(match_id)
        home, away = teams[match_id]
        opponent_of = {home: away, away: home}
        for name, rows in match_tables(match_id, events, opponent_of, stages[match_id]).items():
            collected[name].extend(rows)
        for team in opponent_of:
            for row in state_minutes(events, goal_events(events, team)):
                collected["minutes"].append({"match_id": match_id, "team": team, "stage": stages[match_id], **row})
    return {name: pd.DataFrame(rows) for name, rows in collected.items()}


def put(out: dict[str, tuple[float, int]], name: str, values: pd.Series) -> None:
    values = values.dropna()
    if len(values):
        out[name] = (float(values.astype(float).mean()), len(values))


def per100(out: dict[str, tuple[float, int]], name: str, count: float, possessions: int) -> None:
    if possessions:
        out[name] = (float(count) / possessions * 100, possessions)


def entry_metrics(out: dict[str, tuple[float, int]], entries: pd.DataFrame, n_poss: int) -> None:
    for zone in ZONES:
        cell = entries[entries["zone"] == zone]
        per100(out, f"{zone}_entries_per100", len(cell), n_poss)
        per100(out, f"{zone}_possession_share_pct", cell["possession"].astype(str).add("-" + cell["period"].astype(str)).add("-" + cell["match_id"].astype(str)).nunique(), n_poss)
        per100(out, f"{zone}_xg_after_entries_per100", cell["xg_after"].sum(), n_poss)
        put(out, f"{zone}_shot_share", cell["shot_after"])
        put(out, f"{zone}_xg_per_entry", cell["xg_after"])
        for method in METHODS:
            put(out, f"{zone}_method_share_{method}", cell["method"] == method)
            own = cell[cell["method"] == method]
            put(out, f"{zone}_shot_share_method_{method}", own["shot_after"])
        groups = [(f"lane_{lane}", cell["lane"] == lane) for lane in LANES]
        groups += [(f"side_{side}", cell["lane"].map(SIDE_OF_LANE) == side) for side in SIDES]
        for name, mask in groups:
            own = cell[mask]
            put(out, f"{zone}_share_{name}", mask)
            per100(out, f"{zone}_per100_{name}", len(own), n_poss)
            put(out, f"{zone}_shot_share_{name}", own["shot_after"])
            put(out, f"{zone}_xg_per_entry_{name}", own["xg_after"])
            per100(out, f"{zone}_xg_per100_{name}", own["xg_after"].sum(), n_poss)
        for side in SIDES:
            put(out, f"{zone}_share_end_side_{side}", cell["end_lane"].map(SIDE_OF_LANE) == side)


def shot_metrics(out: dict[str, tuple[float, int]], shots: pd.DataFrame, n_poss: int) -> None:
    per100(out, "shots_per100", len(shots), n_poss)
    per100(out, "xg_per100", shots["xg"].sum(), n_poss)
    per100(out, "goals_per100", shots["goal"].sum(), n_poss)
    put(out, "xg_per_shot", shots["xg"])
    put(out, "shot_inside_box_share", shots["inside_box"])
    put(out, "shot_head_share", shots["head"])
    put(out, "shot_foot_share", shots["foot"])
    put(out, "shot_defenders_triangle_mean", shots["defenders_in_triangle"])
    put(out, "shot_no_defender_share", (shots["defenders_in_triangle"].dropna() == 0))
    for assist in ASSIST_TYPES:
        put(out, f"shot_assist_share_{assist}", shots["assist_type"] == assist)
    passed = shots[shots["key_pass_lane"].notna()]
    for depth in KEY_PASS_DEPTHS:
        put(out, f"chance_pass_depth_share_{depth}", passed["key_pass_depth"] == depth)
    for side in SIDES:
        put(out, f"chance_pass_side_share_{side}", passed["key_pass_lane"].map(SIDE_OF_LANE) == side)
        own = shots[shots["key_pass_lane"].map(SIDE_OF_LANE) == side]
        per100(out, f"chance_pass_xg_per100_side_{side}", own["xg"].sum(), n_poss)


def cross_metrics(out: dict[str, tuple[float, int]], passes: pd.DataFrame, n_poss: int) -> None:
    put(out, "cross_share_f3_passes", passes["cross"])
    crosses = passes[passes["cross"]]
    per100(out, "crosses_per100", len(crosses), n_poss)
    put(out, "cross_completion", crosses["completed"])
    put(out, "cross_shot_share", crosses["shot_after"])
    for side in SIDES:
        mask = crosses["lane"].map(SIDE_OF_LANE) == side
        put(out, f"cross_side_share_{side}", mask)
        per100(out, f"crosses_per100_side_{side}", mask.sum(), n_poss)
        put(out, f"cross_completion_side_{side}", crosses[mask]["completed"])
        put(out, f"cross_shot_share_side_{side}", crosses[mask]["shot_after"])


def duel_metrics(out: dict[str, tuple[float, int]], duels: pd.DataFrame, n_poss: int) -> None:
    for suffix, data in (("", duels), ("_own_third", duels[duels["own_third"]])):
        put(out, f"tackle_vs_dribbled_past_share{suffix}", data["tackle"])
        per100(out, f"dribbled_past_per100{suffix}", (~data["tackle"].astype(bool)).sum(), n_poss)
        for side in SIDES:
            put(out, f"tackle_vs_dribbled_past_share_side_{side}{suffix}", data[data["side"] == side]["tackle"])


def team_metrics(
    poss: pd.DataFrame, entries: pd.DataFrame, shots: pd.DataFrame, passes: pd.DataFrame, duels: pd.DataFrame
) -> dict[str, tuple[float, int]]:
    out: dict[str, tuple[float, int]] = {}
    open_poss = poss[~poss["set_piece"]]
    n_poss = len(open_poss)
    open_entries, open_shots = entries[~entries["set_piece"]], shots[~shots["set_piece"]]
    open_passes, open_duels = passes[~passes["set_piece"]], duels[~duels["set_piece"]]
    out["opp_possessions"] = (float(n_poss), n_poss)
    out[f"opp_possessions{WITH_SET}"] = (float(len(poss)), len(poss))
    entry_metrics(out, open_entries, n_poss)
    shot_metrics(out, open_shots, n_poss)
    cross_metrics(out, open_passes, n_poss)
    duel_metrics(out, open_duels, n_poss)
    for zone in ZONES:
        per100(out, f"{zone}_entries_per100{WITH_SET}", (entries["zone"] == zone).sum(), len(poss))
    per100(out, f"shots_per100{WITH_SET}", len(shots), len(poss))
    per100(out, f"xg_per100{WITH_SET}", shots["xg"].sum(), len(poss))
    put(out, f"xg_per_shot{WITH_SET}", shots["xg"])
    return out


def build_summary(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    names = ("poss", "entries", "shots", "passes", "duels")
    rows: list[dict] = []
    for split_type, split_value, keep in split_specs():
        grouped = {n: dict(tuple(tables[n][keep(tables[n])].groupby("team"))) for n in names}
        played = tables["minutes"][keep(tables["minutes"])].groupby("team")["minutes"].sum()
        for team in sorted(grouped["poss"]):
            own = [grouped[n].get(team, tables[n].iloc[0:0]) for n in names]
            for metric, (value, n) in team_metrics(*own).items():
                if not np.isnan(value):
                    rows.append(
                        {
                            "split_type": split_type,
                            "split_value": split_value,
                            "team": team,
                            "metric": metric,
                            "value": value,
                            "n": n,
                            "minutes": float(played.get(team, np.nan)),
                        }
                    )
    return finish_summary(pd.DataFrame(rows))


def finish_summary(rows: pd.DataFrame) -> pd.DataFrame:
    table = add_reference(rows)
    table["show"] = (table["split_type"] != "game_state") | (table["minutes"] >= MIN_SHOW_MINUTES)
    table = table[~((table["split_type"] == "match") & (table["team"] != TEAM))].copy()
    mask = table["split_type"] == "match"
    table.loc[mask, "split_value"] = table.loc[mask, "split_value"].astype(int).map(match_labels())
    columns = ["split_type", "split_value", "team", "metric", "value", "n", "minutes", "show", "mean_24", "median_24", "rank", "n_teams"]
    return table[columns].reset_index(drop=True)


def ratio_parts(tables: dict[str, pd.DataFrame]) -> dict[str, tuple[float, float]]:
    poss = tables["poss"][~tables["poss"]["set_piece"]]
    n_poss = len(poss)
    out: dict[str, tuple[float, float]] = {}
    for zone in ZONES:
        cell = tables["entries"][(tables["entries"]["zone"] == zone) & ~tables["entries"]["set_piece"]]
        out[f"{zone}_entries_per100"] = (100 * len(cell), n_poss)
        out[f"{zone}_xg_per_entry"] = (cell["xg_after"].sum(), len(cell))
        out[f"{zone}_shot_share"] = (cell["shot_after"].sum(), len(cell))
        for side in SIDES:
            own = cell[cell["lane"].map(SIDE_OF_LANE) == side]
            out[f"{zone}_share_side_{side}"] = (len(own), len(cell))
            out[f"{zone}_per100_side_{side}"] = (100 * len(own), n_poss)
            out[f"{zone}_xg_per_entry_side_{side}"] = (own["xg_after"].sum(), len(own))
            out[f"{zone}_xg_per100_side_{side}"] = (100 * own["xg_after"].sum(), n_poss)
        for lane in LANES:
            out[f"{zone}_share_lane_{lane}"] = ((cell["lane"] == lane).sum(), len(cell))
    shots = tables["shots"][~tables["shots"]["set_piece"]]
    out["xg_per100"] = (100 * shots["xg"].sum(), n_poss)
    out["shots_per100"] = (100 * len(shots), n_poss)
    passes = tables["passes"][~tables["passes"]["set_piece"]]
    out["cross_share_f3_passes"] = (passes["cross"].sum(), len(passes))
    return out


def build_adjusted(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    regular = {
        n: tables[n][tables[n]["period"].isin(REGULAR_PERIODS)] for n in ("poss", "entries", "shots", "passes")
    }
    rows = []
    for match_id, label in sorted(match_labels().items(), key=lambda item: item[1]):
        game = regular["poss"][(regular["poss"]["match_id"] == match_id) & (regular["poss"]["team"] == TEAM)]
        opponent = game["opponent"].iloc[0]
        here = ratio_parts(
            {n: t[(t["match_id"] == match_id) & (t["team"] == TEAM)] for n, t in regular.items()}
        )
        elsewhere = ratio_parts(
            {n: t[(t["opponent"] == opponent) & (t["team"] != TEAM)] for n, t in regular.items()}
        )
        for metric, (top, bottom) in here.items():
            other_top, other_bottom = elsewhere[metric]
            rows.append(
                {
                    "match": label,
                    "opponent": opponent,
                    "metric": metric,
                    "numerator": top,
                    "denominator": bottom,
                    "vs_england": top / bottom if bottom else np.nan,
                    "other_matches": other_top / other_bottom if other_bottom else np.nan,
                    "n_other_matches": other_bottom,
                }
            )
    table = pd.DataFrame(rows)
    table["difference"] = table["vs_england"] - table["other_matches"]
    weight = table["denominator"].where(table["difference"].notna(), 0)
    table["expected_numerator"] = table["other_matches"] * weight
    grouped = table.groupby("metric")
    totals = grouped[["numerator", "denominator", "expected_numerator"]].sum()
    table["england_pooled"] = table["metric"].map(totals["numerator"] / totals["denominator"])
    table["expected_pooled"] = table["metric"].map(totals["expected_numerator"] / totals["denominator"])
    table["mean_difference"] = grouped["difference"].transform("mean")
    table["matches_above_own_level"] = grouped["difference"].transform(lambda d: int((d > 0).sum()))
    table["matches_with_value"] = grouped["difference"].transform("count")
    return table


def england_events(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    entries = tables["entries"][tables["entries"]["team"] == TEAM].assign(event="entry")
    shots = tables["shots"][tables["shots"]["team"] == TEAM].assign(event="shot")
    both = pd.concat([entries, shots], ignore_index=True).sort_values(["match_id", "index"])
    both["match"] = both["match_id"].map(match_labels())
    both["england_side"] = both["lane"].map(SIDE_OF_LANE)
    both["opponent_side"] = both["england_side"].map({"left": "right", "centre": "centre", "right": "left"})
    return both.rename(columns={"team": "defending_team"}).reset_index(drop=True)


def england_duels(duels: pd.DataFrame) -> pd.DataFrame:
    own = duels[(duels["team"] == TEAM) & ~duels["set_piece"]]
    rows = []
    for period_label, periods in (("regular_time", REGULAR_PERIODS), ("extra_time", (3, 4))):
        data = own[own["period"].isin(periods)]
        for zone_label, zone in (("all_pitch", data), ("own_third", data[data["own_third"]])):
            for (player, side), cell in zone.groupby(["player", "side"]):
                rows.append((period_label, zone_label, surname(player), side, cell))
            for player, cell in zone.groupby("player"):
                rows.append((period_label, zone_label, surname(player), "all", cell))
            for side, cell in zone.groupby("side"):
                rows.append((period_label, zone_label, TEAM, side, cell))
    return pd.DataFrame(
        [
            {
                "periods": p,
                "zone": z,
                "player": player,
                "side": side,
                "tackles": int(cell["tackle"].sum()),
                "dribbled_past": int((~cell["tackle"].astype(bool)).sum()),
                "tackle_share": float(cell["tackle"].mean()),
                "n": len(cell),
            }
            for p, z, player, side, cell in rows
        ]
    )


def receipt_table() -> pd.DataFrame:
    teams = match_teams()
    stages = stage_of()
    rows = []
    for match_id in all_match_ids():
        events = load_match(match_id)
        frames = load_frames(match_id)
        by_id = {e["id"]: e for e in events}
        home, away = teams[match_id]
        opponent_of = {home: away, away: home}
        goals = {team: goal_events(events, team) for team in opponent_of}
        for part in match_parts(events):
            attacking = part["owner"]
            defending = opponent_of[attacking]
            shots = [e for e in part["owner_events"] if e["type"]["name"] == "Shot" and not is_penalty(e)]
            for event in part["owner_events"]:
                kind = event["type"]["name"]
                if kind == "Ball Receipt*":
                    if "outcome" in event.get("ball_receipt", {}):
                        continue
                    source = related_pass(event, by_id)
                    if source is not None and is_restart_pass(source):
                        continue
                elif kind == "Pass":
                    if "outcome" in event["pass"] or is_restart_pass(event):
                        continue
                else:
                    continue
                x, y = event["location"][:2]
                if not RECEIPT_X_RANGE[0] <= x:
                    continue
                frame = frames.get(event["id"])
                valid = frame is not None and frame_has_valid_perspective(event, frame)
                after = [s["shot"]["statsbomb_xg"] for s in shots if s["index"] > event["index"]]
                later_entry = x < FINAL_THIRD_X and any(
                    e["index"] > event["index"] and e["type"]["name"] in ("Pass", "Carry", "Ball Receipt*")
                    and "outcome" not in e.get("ball_receipt", {})
                    and e["location"][0] >= FINAL_THIRD_X
                    for e in part["owner_events"]
                )
                row = {
                    "match_id": match_id,
                    "team": defending,
                    "opponent": attacking,
                    "stage": stages[match_id],
                    "period": event["period"],
                    "game_state": state_of(goal_diff_before(goals[defending], event["index"])),
                    "set_piece": event["play_pattern"]["name"] in EXCLUDED_PATTERNS,
                    "event_id": event["id"],
                    "kind": "receipt" if kind == "Ball Receipt*" else "pass",
                    "player": event["player"]["name"],
                    "x": x,
                    "y": y,
                    "lane": lane_of(y),
                    "zone": "50_80" if x < FINAL_THIRD_X else "80_102" if x < BOX_X else "102_plus",
                    "has_frame": frame is not None,
                    "valid_frame": valid,
                    "visible_share": np.nan,
                    "n_ahead": np.nan,
                    "n_behind": np.nan,
                    "shot_after": bool(after),
                    "xg_after": float(sum(after)),
                    "entry_after": bool(later_entry),
                }
                if valid:
                    row["visible_share"] = visible_share(frame, disc_points((x, y), NEIGHBOUR_RADIUS))
                    row["n_ahead"], row["n_behind"] = neighbours_ahead_behind(frame, (x, y))
                rows.append(row)
    return pd.DataFrame(rows)


def coverage_table(receipts: pd.DataFrame) -> pd.DataFrame:
    data = receipts[receipts["period"].isin(REGULAR_PERIODS) & ~receipts["set_piece"]].copy()
    data["covered"] = data["visible_share"] >= COVERAGE_MIN_SHARE
    data["group"] = np.where(data["team"] == TEAM, "england_defending", "others_defending")
    rows = []
    cuts = [
        ("all", pd.Series("all", index=data.index)),
        ("zone", data["zone"]),
        ("lane", data["lane"]),
        ("outcome", pd.Series(np.where(data["shot_after"], "shot_after", "no_shot"), index=data.index)),
        ("zone_outcome", data["zone"] + "|" + np.where(data["shot_after"], "shot_after", "no_shot")),
    ]
    for kind, frame in data.groupby("kind"):
        for cut, labels in cuts:
            for (group, value), cell in frame.groupby(["group", labels.loc[frame.index]]):
                valid = cell[cell["valid_frame"]]
                rows.append(
                    {
                        "kind": kind,
                        "cut": cut,
                        "value": value,
                        "group": group,
                        "n_events": len(cell),
                        "has_frame_share": cell["has_frame"].mean(),
                        "valid_frame_share": cell["valid_frame"].mean(),
                        "visible_share_median": valid["visible_share"].median(),
                        "share_of_valid_frames_covered": valid["covered"].mean(),
                        "share_of_events_covered": cell["covered"].mean(),
                    }
                )
    return pd.DataFrame(rows)


def between_lines_summary(receipts: pd.DataFrame, minutes: pd.DataFrame) -> pd.DataFrame:
    data = receipts[
        (receipts["kind"] == "receipt") & (receipts["x"] < BOX_X) & ~receipts["set_piece"]
    ].copy()
    data["main"] = (data["n_ahead"] >= BETWEEN_MAIN_MIN) & (data["n_behind"] >= BETWEEN_MAIN_MIN)
    data["sens"] = (data["n_ahead"] >= BETWEEN_SENS_MIN) & (data["n_behind"] >= BETWEEN_SENS_MIN)
    rows = []
    for split_type, split_value, keep in split_specs():
        played = minutes[keep(minutes)].groupby("team")["minutes"].sum()
        for team, framed in data[keep(data)].groupby("team"):
            out: dict[str, tuple[float, int]] = {}
            cell = framed[framed["visible_share"] >= COVERAGE_MIN_SHARE]
            for suffix, cut in COVERAGE_CUTS[1:]:
                strict = framed[framed["visible_share"] >= cut]
                put(out, f"between_lines_share_main{suffix}", strict["main"])
                put(out, f"between_lines_xg_after_main{suffix}", strict.loc[strict["main"], "xg_after"])
            for name in ("main", "sens"):
                put(out, f"between_lines_share_{name}", cell[name])
                hit = cell[cell[name]]
                put(out, f"between_lines_shot_after_{name}", hit["shot_after"])
                put(out, f"between_lines_xg_after_{name}", hit["xg_after"])
                put(out, f"between_lines_entry_after_{name}", hit.loc[hit["x"] < FINAL_THIRD_X, "entry_after"])
                for lane in LANES:
                    put(out, f"between_lines_lane_share_{lane}_{name}", hit["lane"] == lane)
                    put(out, f"between_lines_share_in_lane_{lane}_{name}", cell.loc[cell["lane"] == lane, name])
            put(out, "between_lines_other_receptions_shot_after", cell.loc[~cell["main"], "shot_after"])
            for metric, (value, n) in out.items():
                rows.append(
                    {
                        "split_type": split_type,
                        "split_value": split_value,
                        "team": team,
                        "metric": metric,
                        "value": value,
                        "n": n,
                        "minutes": float(played.get(team, np.nan)),
                    }
                )
    return finish_summary(pd.DataFrame(rows))


def chart_entries(summary: pd.DataFrame) -> None:
    total = total_rows(summary)
    england = total[total["team"] == TEAM].set_index("metric")
    names = ["England left\nwing", "England left\nhalf-space", "Centre", "England right\nhalf-space", "England right\nwing"]
    figure, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    panels = (
        (axes[0], "box_per100_lane_{}", "Box entries conceded per 100 opponent possessions", 1.0),
        (axes[1], "box_xg_per100_lane_{}", "xG after those entries, per 100 opponent possessions", 1.0),
    )
    positions = np.arange(len(LANES))
    for axis, pattern, title, factor in panels:
        rows = england.loc[[pattern.format(lane) for lane in LANES]]
        axis.bar(positions - 0.2, rows["value"] * factor, 0.4, color="#d62728", label="England")
        axis.bar(positions + 0.2, rows["mean_24"] * factor, 0.4, color="#999999", label="24-team mean")
        for position, (value, rank) in enumerate(zip(rows["value"], rows["rank"])):
            axis.text(position - 0.2, value * factor, f"{value * factor:.2f}\n{rank:.0f}th" if rank > 3 else f"{value * factor:.2f}\n{['1st', '2nd', '3rd'][int(rank) - 1]}", ha="center", va="bottom", fontsize=8)
        axis.set_xticks(positions, names, fontsize=8)
        axis.set_title(title, fontsize=10)
        axis.set_ylim(0, max(rows["value"].max(), rows["mean_24"].max()) * factor * 1.25)
    axes[0].legend(frameon=False)
    figure.suptitle(
        "England, box entries by lane where they start (regular time, corners and free kicks excluded); "
        "rank 1 = most conceded of 24",
        fontsize=11,
    )
    figure.tight_layout()
    figure.savefig(ENTRIES_CHART, dpi=130, bbox_inches="tight")
    plt.close(figure)


def chart_shots(shots: pd.DataFrame) -> None:
    data = shots[(shots["team"] == TEAM) & shots["period"].isin(REGULAR_PERIODS) & ~shots["set_piece"]]
    pitch = VerticalPitch(pitch_type="statsbomb", half=True, line_color="#777777")
    figure, axis = pitch.draw(figsize=(9, 9))
    for goal, colour, label in ((False, "#4c72b0", "Shot"), (True, "#d62728", "Goal")):
        cell = data[data["goal"] == goal]
        pitch.scatter(
            cell["x"], cell["y"], s=cell["xg"] * 900 + 20, ax=axis, color=colour,
            alpha=0.55 if not goal else 0.9, edgecolors="black", linewidth=0.6, label=f"{label} ({len(cell)})",
        )
    axis.text(8, 75, "England's RIGHT\n(opponent's left)", ha="center", fontsize=9)
    axis.text(72, 75, "England's LEFT\n(opponent's right)", ha="center", fontsize=9)
    legend = axis.legend(loc="lower center", ncol=2, frameon=False)
    for handle in legend.legend_handles:
        handle.set_sizes([80])
    axis.set_title(
        f"Shots England conceded, regular time, no corners / free kicks / penalties\n"
        f"{len(data)} shots, {data['xg'].sum():.2f} xG; England goal at the top; circle area = xG",
        fontsize=11,
    )
    figure.savefig(SHOTS_CHART, dpi=130, bbox_inches="tight")
    plt.close(figure)


def export() -> None:
    tables = build_tables()
    summary = build_summary(tables)
    receipts = receipt_table()
    coverage = coverage_table(receipts)
    spaces = between_lines_summary(receipts, tables["minutes"])
    summary = pd.concat([summary, spaces], ignore_index=True)
    summary.to_csv(SUMMARY_FILE, index=False)
    build_consistency(summary).to_csv(CONSISTENCY_FILE, index=False)
    build_adjusted(tables).to_csv(ADJUSTED_FILE, index=False)
    england_events(tables).to_csv(ENGLAND_FILE, index=False)
    england_duels(tables["duels"]).to_csv(DUELS_FILE, index=False)
    coverage.to_csv(COVERAGE_FILE, index=False)
    receipts[receipts["team"] == TEAM].to_csv(RECEIPTS_FILE, index=False)
    chart_entries(summary)
    chart_shots(tables["shots"])


if __name__ == "__main__":
    export()
