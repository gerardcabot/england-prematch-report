import json
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import chi2

from build_up import (
    BOX_X,
    BOX_Y,
    FINAL_THIRD_X,
    GAME_STATES,
    HALFWAY_X,
    LANES,
    METRES_PER_YARD,
    PROCESSED_DIR,
    controlled_point,
    is_counted_location,
    is_long_wyscout,
    is_progressive,
    lane_of,
    load_match,
    match_teams,
    split_possessions,
    stage_of,
    third_of,
    timestamp_seconds,
)
from download_data import MATCHES_FILE, all_match_ids
from england_positions import TEAM, display_names
from match_timeline import goal_diff_before, goal_events, state_of
from possession_style import (
    COUNTER_PLAY_PATTERN,
    DIRECTIONS,
    EXTRA_TIME_PERIODS,
    REGULAR_PERIODS,
    RESTART_PLAY_PATTERNS,
    STAGES,
    STOPPAGE_TYPES,
    add_reference,
    direction_of,
    is_restart_pass,
    shots_summary,
    state_minutes,
)

RECOVERIES_FILE = PROCESSED_DIR / "attacking_transition_recoveries.csv"
SUMMARY_FILE = PROCESSED_DIR / "attacking_transition_summary.csv"
PLAYERS_FILE = PROCESSED_DIR / "attacking_transition_players.csv"
CONSISTENCY_FILE = PROCESSED_DIR / "attacking_transition_consistency.csv"
HAZARD_FILE = PROCESSED_DIR / "attacking_transition_loss_hazard.csv"

OTHER_PLAY_PATTERN = "Other"
KEEPER_PLAY_PATTERN = "From Keeper"
FIRST_DECISION_SECONDS = 5.0
RETENTION_SECONDS = 5.0
MAIN_RETENTION_SECONDS = 10
EXTRA_RETENTION_SECONDS = (10, 15)
HAZARD_EDGES = (0.0, 2.5, 5.0, 7.5, 10.0, 12.5, 15.0, 17.5, 20.0, 25.0, 30.0, 40.0, 60.0)
HAZARD_EVENTS = ("loss", "final_third_entry", "shot")
OTHER_TEAMS_GROUP = "other_23_teams"
DANGER_WINDOWS = (10, 15, 20)
MAIN_WINDOW = 15
RECOVERY_THIRDS = ("own", "middle", "final")
OUTCOMES = ("kept", "lost_in_play", "out_or_foul_against", "won_restart", "other")
PLAYER_ROLES = ("first_action", "first_pass_receiver", "progressive_action", "final_third_entry", "shooter")
CONSISTENCY_METRICS = (
    "recovery_share_of_possessions",
    "zone_share_own",
    "zone_share_middle",
    "zone_share_final",
    "opp_half_share",
    "first_pass_within_5s_share",
    "first_pass_direction_share_forward",
    "first_pass_completion",
    "first_pass_long_share",
    "metres_gained_5s_mean",
    "retention_kept_share_10s",
    "retention_lost_in_play_share_10s",
    "lost_in_play_opp_shot_share_10s",
    "reach_final_third_15s",
    "reach_box_15s",
    "shot_15s_share",
    "np_xg_15s_per_recovery",
    "shot_possession_share",
    "np_xg_possession_per_recovery",
    "final_third_entry_15s_share",
    "entry_lane_share_left",
    "entry_lane_share_centre",
    "entry_lane_share_right",
    "from_counter_share_of_recoveries",
    "from_counter_share_of_possessions",
)
HEADLINE_METRICS = (
    "recovery_share_of_possessions",
    "opp_half_share",
    "zone_share_final",
    "first_pass_within_5s_share",
    "first_pass_direction_share_forward",
    "first_pass_completion",
    "metres_gained_5s_mean",
    "retention_kept_share_10s",
    "retention_lost_in_play_share_10s",
    "reach_final_third_15s",
    "reach_box_15s",
    "shot_15s_share",
    "np_xg_15s_per_recovery",
    "shot_possession_share",
    "np_xg_possession_per_recovery",
)
NO_KEEPER_SUFFIX = "_no_keeper"


def live_elapsed(ordered: list[dict], origin: dict) -> dict[str, float]:
    times = [timestamp_seconds(e) for e in ordered]
    cumulative = [0.0]
    for position in range(len(ordered) - 1):
        current, following = ordered[position], ordered[position + 1]
        stopped = (
            current["type"]["name"] in STOPPAGE_TYPES
            or following["type"]["name"] in STOPPAGE_TYPES
            or is_restart_pass(following)
        )
        cumulative.append(cumulative[-1] + (0.0 if stopped else times[position + 1] - times[position]))
    base = cumulative[next(i for i, e in enumerate(ordered) if e["id"] == origin["id"])]
    return {event["id"]: value - base for event, value in zip(ordered, cumulative)}


def is_in_play_start(part: dict) -> bool:
    pattern = part["play_pattern"]
    return (
        not is_restart_pass(part["first_owner"])
        and pattern not in RESTART_PLAY_PATTERNS
        and pattern != OTHER_PLAY_PATTERN
    )


def match_parts(events: list[dict]) -> list[dict]:
    parts = []
    for _, chain in split_possessions(events):
        for period in sorted({e["period"] for e in chain}):
            ordered = sorted((e for e in chain if e["period"] == period), key=lambda e: e["index"])
            owner = ordered[0]["possession_team"]["name"]
            owner_events = [e for e in ordered if e["team"]["name"] == owner]
            counted = [e for e in owner_events if is_counted_location(e)]
            if not counted:
                continue
            parts.append(
                {
                    "ordered": ordered,
                    "owner": owner,
                    "period": period,
                    "possession": ordered[0]["possession"],
                    "owner_events": owner_events,
                    "first_owner": owner_events[0],
                    "first_counted": counted[0],
                    "play_pattern": ordered[0]["play_pattern"]["name"],
                }
            )
    return parts


def is_recovery(parts: list[dict], position: int) -> bool:
    part = parts[position]
    return position > 0 and parts[position - 1]["owner"] != part["owner"] and is_in_play_start(part)


def ended_offside(part: dict) -> bool:
    return any(
        e["type"]["name"] == "Offside"
        or (e["type"]["name"] == "Pass" and e["pass"].get("outcome", {}).get("name") == "Pass Offside")
        for e in part["owner_events"]
    )


def is_own_restart_signal(event: dict, part: dict) -> bool:
    if event["id"] == part["first_owner"]["id"]:
        return False
    if is_restart_pass(event):
        return True
    return event["type"]["name"] == "Foul Won" and not event.get("foul_won", {}).get("advantage", False)


def retention_outcome(
    part: dict, following: dict | None, elapsed: dict[str, float], window_seconds: float = RETENTION_SECONDS
) -> str:
    window = [e for e in part["owner_events"] if elapsed[e["id"]] <= window_seconds]
    if any(e["type"]["name"] == "Shot" for e in window):
        return "kept"
    if any(is_own_restart_signal(e, part) for e in window):
        return "won_restart"
    last = part["ordered"][-1]
    if elapsed[last["id"]] + (last.get("duration", 0.0) or 0.0) >= window_seconds:
        return "kept"
    if following is None or following["period"] != part["period"]:
        return "other"
    first = following["first_owner"]
    restart = first["pass"].get("type", {}).get("name") if is_restart_pass(first) else None
    if following["owner"] == part["owner"]:
        if is_in_play_start(following):
            return "kept"
        return "other" if following["play_pattern"] == OTHER_PLAY_PATTERN else "won_restart"
    if is_in_play_start(following):
        return "lost_in_play"
    if following["play_pattern"] == OTHER_PLAY_PATTERN or restart == "Kick Off" or ended_offside(part):
        return "other"
    return "out_or_foul_against"


def in_box(point: list[float]) -> bool:
    return point[0] >= BOX_X and BOX_Y[0] <= point[1] <= BOX_Y[1]


def path_end(event: dict) -> list[float] | None:
    kind = event["type"]["name"]
    if kind == "Pass" and "outcome" not in event["pass"]:
        return event["pass"]["end_location"][:2]
    if kind == "Carry":
        return event["carry"]["end_location"][:2]
    return None


def is_final_third_entry(event: dict) -> bool:
    end = path_end(event)
    return end is not None and event["location"][0] < FINAL_THIRD_X <= end[0]


def is_progressive_action(event: dict) -> bool:
    end = path_end(event)
    if end is None:
        return False
    if event["type"]["name"] == "Pass" and event["pass"].get("type", {}).get("name") == "Throw-in":
        return False
    return is_progressive(event["location"][:2], end)


def player_name(event: dict) -> str | None:
    return event.get("player", {}).get("name")


def opponent_fields(following: dict, suffix: str) -> dict:
    shot, xg = shots_summary(following["owner_events"])
    start_x = following["first_counted"]["location"][0]
    return {
        f"opp_next_possession{suffix}": following["possession"],
        f"opp_next_shot{suffix}": shot,
        f"opp_next_np_xg{suffix}": xg,
        f"opp_next_start_x{suffix}": start_x,
        f"opp_next_start_third{suffix}": third_of(start_x),
    }


def possession_end(part: dict, elapsed: dict[str, float]) -> float:
    last = part["ordered"][-1]
    return elapsed[last["id"]] + (last.get("duration", 0.0) or 0.0)


def recovery_row(part: dict, following: dict | None) -> dict:
    owner_events = part["owner_events"]
    first_owner = part["first_owner"]
    elapsed = live_elapsed(part["ordered"], first_owner)
    x, y = part["first_counted"]["location"][:2]
    start_third = third_of(x)
    row: dict = {
        "period": part["period"],
        "possession": part["possession"],
        "first_event_id": first_owner["id"],
        "play_pattern": part["play_pattern"],
        "from_counter": part["play_pattern"] == COUNTER_PLAY_PATTERN,
        "keeper_start": part["play_pattern"] == KEEPER_PLAY_PATTERN,
        "start_x": x,
        "start_y": y,
        "start_third": start_third,
        "opp_half": x >= HALFWAY_X,
        "start_lane": lane_of(y),
        "start_in_box": in_box([x, y]),
        "how": first_owner["type"]["name"],
        "first_player": player_name(first_owner),
    }
    first_pass = next((e for e in owner_events if e["type"]["name"] == "Pass"), None)
    if first_pass is not None and elapsed[first_pass["id"]] > FIRST_DECISION_SECONDS:
        first_pass = None
    row["has_first_pass_5s"] = first_pass is not None
    if first_pass is not None:
        details = first_pass["pass"]
        completed = "outcome" not in details
        row.update(
            {
                "first_pass_direction": direction_of(details["angle"], details["length"]),
                "first_pass_completed": completed,
                "first_pass_long": is_long_wyscout(details["length"], details["height"]["name"]),
                "first_pass_under_pressure": bool(first_pass.get("under_pressure", False)),
                "first_pass_receiver": details.get("recipient", {}).get("name") if completed else None,
            }
        )
    decision = [e for e in owner_events if elapsed[e["id"]] <= FIRST_DECISION_SECONDS]
    decision_points = [p for p in map(controlled_point, decision) if p is not None]
    gain = decision_points[-1][0] - x if decision_points else np.nan
    row["gain_5s_yards"] = gain
    row["gain_5s_metres"] = gain * METRES_PER_YARD
    outcome = retention_outcome(part, following, elapsed)
    row["outcome_5s"] = outcome
    row["live_seconds"] = max(
        elapsed[part["ordered"][-1]["id"]] + (part["ordered"][-1].get("duration", 0.0) or 0.0), 0.0
    )
    if outcome == "lost_in_play":
        row.update(opponent_fields(following, ""))
    for seconds in EXTRA_RETENTION_SECONDS:
        row[f"outcome_{seconds}s"] = retention_outcome(part, following, elapsed, seconds)
    if row[f"outcome_{MAIN_RETENTION_SECONDS}s"] == "lost_in_play":
        row.update(opponent_fields(following, f"_{MAIN_RETENTION_SECONDS}s"))
    for window in DANGER_WINDOWS:
        events = [e for e in owner_events if elapsed[e["id"]] <= window]
        points = [p for p in map(controlled_point, events) if p is not None]
        shot, xg = shots_summary(events)
        row[f"reach_final_third_{window}s"] = any(p[0] >= FINAL_THIRD_X for p in points)
        row[f"reach_box_{window}s"] = any(in_box(p) for p in points)
        row[f"shot_{window}s"] = shot
        row[f"np_xg_{window}s"] = xg
    row["shot_possession"], row["np_xg_possession"] = shots_summary(owner_events)
    main = [e for e in owner_events if elapsed[e["id"]] <= MAIN_WINDOW]
    entry = next((e for e in main if is_final_third_entry(e)), None) if x < FINAL_THIRD_X else None
    row["entry_15s"] = entry is not None
    row["entry_15s_lane"] = lane_of(path_end(entry)[1]) if entry is not None else None
    row["entry_15s_player"] = player_name(entry) if entry is not None else None
    row["progressive_15s_players"] = [player_name(e) for e in main if is_progressive_action(e)]
    row["shooters_15s"] = [player_name(e) for e in main if e["type"]["name"] == "Shot"]
    return row


def build_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    teams = match_teams()
    stages = stage_of()
    recovery_rows: list[dict] = []
    possession_rows: list[dict] = []
    minute_rows: list[dict] = []
    for match_id in all_match_ids():
        events = load_match(match_id)
        sides = {
            team: (opponent, goal_events(events, team))
            for team, opponent in zip(teams[match_id], reversed(teams[match_id]))
        }
        stage = stages[match_id]
        parts = match_parts(events)
        for position, part in enumerate(parts):
            owner = part["owner"]
            opponent, goals = sides[owner]
            keys = {
                "match_id": match_id,
                "team": owner,
                "opponent": opponent,
                "stage": stage,
                "extra_time": part["period"] in EXTRA_TIME_PERIODS,
                "game_state": state_of(goal_diff_before(goals, part["ordered"][0]["index"])),
            }
            shot, xg = shots_summary(part["owner_events"])
            recovered = is_recovery(parts, position)
            possession_rows.append(
                {
                    **keys,
                    "period": part["period"],
                    "from_counter": part["play_pattern"] == COUNTER_PLAY_PATTERN,
                    "shot": shot,
                    "np_xg": xg,
                }
            )
            if recovered:
                following = parts[position + 1] if position + 1 < len(parts) else None
                recovery_rows.append({**keys, **recovery_row(part, following)})
        for team, (opponent, goals) in sides.items():
            for row in state_minutes(events, goals):
                minute_rows.append({"match_id": match_id, "team": team, "opponent": opponent, "stage": stage, **row})
    return pd.DataFrame(recovery_rows), pd.DataFrame(possession_rows), pd.DataFrame(minute_rows)


def mean_of(series: pd.Series) -> tuple[float, int]:
    values = series.dropna()
    return (float(values.astype(float).mean()) if len(values) else np.nan, len(values))


def category_shares(prefix: str, series: pd.Series, categories: tuple[str, ...]) -> dict[str, tuple[float, int]]:
    values = series.dropna()
    n = len(values)
    return {f"{prefix}{c}": (float((values == c).mean()) if n else np.nan, n) for c in categories}


def danger_metrics(data: pd.DataFrame) -> dict[str, tuple[float, int]]:
    out: dict[str, tuple[float, int]] = {}
    outside_third = data[data["start_x"] < FINAL_THIRD_X]
    outside_box = data[~data["start_in_box"].astype(bool)]
    for window in DANGER_WINDOWS:
        out[f"reach_final_third_{window}s"] = mean_of(outside_third[f"reach_final_third_{window}s"])
        out[f"reach_box_{window}s"] = mean_of(outside_box[f"reach_box_{window}s"])
        out[f"shot_{window}s_share"] = mean_of(data[f"shot_{window}s"])
        out[f"np_xg_{window}s_per_recovery"] = mean_of(data[f"np_xg_{window}s"])
    out["shot_possession_share"] = mean_of(data["shot_possession"])
    out["np_xg_possession_per_recovery"] = mean_of(data["np_xg_possession"])
    return out


def retention_columns() -> list[tuple[float, str, str]]:
    return [(RETENTION_SECONDS, "outcome_5s", "")] + [
        (seconds, f"outcome_{seconds}s", f"_{seconds}s") for seconds in EXTRA_RETENTION_SECONDS
    ]


def core_metrics(data: pd.DataFrame, how_types: tuple[str, ...]) -> dict[str, tuple[float, int]]:
    out: dict[str, tuple[float, int]] = {}
    out.update(category_shares("zone_share_", data["start_third"], RECOVERY_THIRDS))
    out["opp_half_share"] = mean_of(data["opp_half"])
    out.update(category_shares("lane_share_", data["start_lane"], LANES))
    out.update(category_shares("how_share_", data["how"], how_types))
    out["first_pass_within_5s_share"] = mean_of(data["has_first_pass_5s"])
    passed = data[data["has_first_pass_5s"].astype(bool)]
    out.update(category_shares("first_pass_direction_share_", passed["first_pass_direction"], DIRECTIONS))
    out["first_pass_completion"] = mean_of(passed["first_pass_completed"])
    out["first_pass_long_share"] = mean_of(passed["first_pass_long"])
    out["first_pass_under_pressure_share"] = mean_of(passed["first_pass_under_pressure"])
    out["metres_gained_5s_mean"] = mean_of(data["gain_5s_metres"])
    gains = data["gain_5s_metres"].dropna()
    out["metres_gained_5s_median"] = (float(gains.median()) if len(gains) else np.nan, len(gains))
    out["yards_gained_5s_mean"] = mean_of(data["gain_5s_yards"])
    for seconds, column, suffix in retention_columns():
        for outcome in OUTCOMES:
            out[f"retention_{outcome}_share{suffix}"] = mean_of(data[column] == outcome)
    for suffix in ("", f"_{MAIN_RETENTION_SECONDS}s"):
        lost = data[data[f"outcome{suffix or '_5s'}"] == "lost_in_play"]
        out[f"lost_in_play_opp_shot_share{suffix}"] = mean_of(lost[f"opp_next_shot{suffix}"])
        out[f"lost_in_play_opp_np_xg_per_loss{suffix}"] = mean_of(lost[f"opp_next_np_xg{suffix}"])
        out[f"opp_np_xg_after_loss_per_recovery{suffix}"] = mean_of(data[f"opp_next_np_xg{suffix}"].fillna(0.0))
        starts = category_shares(
            "lost_in_play_opp_start_share_", lost[f"opp_next_start_third{suffix}"], RECOVERY_THIRDS
        )
        out.update({f"{metric}{suffix}": value for metric, value in starts.items()})
    out.update(danger_metrics(data))
    entry_base = data[data["start_x"] < FINAL_THIRD_X]
    out["final_third_entry_15s_share"] = mean_of(entry_base["entry_15s"])
    out.update(category_shares("entry_lane_share_", data["entry_15s_lane"], LANES))
    return out


def team_metrics(
    recoveries: pd.DataFrame, possessions: pd.DataFrame, how_types: tuple[str, ...], with_possessions: bool
) -> dict[str, tuple[float, int]]:
    out: dict[str, tuple[float, int]] = {}
    if with_possessions and len(possessions):
        out["recovery_share_of_possessions"] = (len(recoveries) / len(possessions), len(possessions))
        out["from_counter_share_of_possessions"] = mean_of(possessions["from_counter"])
        counters = possessions[possessions["from_counter"]]
        out["from_counter_shot_share"] = mean_of(counters["shot"])
        out["from_counter_np_xg_per_possession"] = mean_of(counters["np_xg"])
    if len(recoveries):
        out.update(core_metrics(recoveries, how_types))
        out["from_counter_share_of_recoveries"] = mean_of(recoveries["from_counter"])
        open_recoveries = recoveries[~recoveries["keeper_start"]]
        if len(open_recoveries):
            without = core_metrics(open_recoveries, how_types)
            out.update({f"{m}{NO_KEEPER_SUFFIX}": without[m] for m in HEADLINE_METRICS if m in without})
            if with_possessions and len(possessions):
                out[f"recovery_share_of_possessions{NO_KEEPER_SUFFIX}"] = (
                    len(open_recoveries) / len(possessions),
                    len(possessions),
                )
    return out


def split_specs(match_ids: list[int]) -> list[tuple[str, str, Callable, bool]]:
    regular = lambda d: d["period"].isin(REGULAR_PERIODS)
    specs: list[tuple[str, str, Callable, bool]] = [
        ("all", "regular_time", regular, True),
        ("all", "extra_time", lambda d: d["period"].isin(EXTRA_TIME_PERIODS), True),
    ]
    for state in GAME_STATES:
        specs.append(("game_state", state, lambda d, s=state: regular(d) & (d["game_state"] == s), True))
    for stage in STAGES:
        specs.append(("stage", stage, lambda d, s=stage: regular(d) & (d["stage"] == s), True))
    for third in RECOVERY_THIRDS:
        specs.append(("recovery_third", third, lambda d, t=third: regular(d) & (d["start_third"] == t), False))
    for match_id in match_ids:
        specs.append(("match", str(match_id), lambda d, m=match_id: regular(d) & (d["match_id"] == m), True))
    return specs


def match_labels() -> dict[int, str]:
    labels = {}
    for match in json.loads(MATCHES_FILE.read_text(encoding="utf-8")):
        home, away = match["home_team"]["home_team_name"], match["away_team"]["away_team_name"]
        if TEAM in (home, away):
            labels[match["match_id"]] = f"{match['match_date']} {away if home == TEAM else home}"
    return labels


def build_summary(recoveries: pd.DataFrame, possessions: pd.DataFrame, minutes: pd.DataFrame) -> pd.DataFrame:
    how_types = tuple(sorted(recoveries["how"].unique()))
    rows: list[dict] = []
    for split_type, split_value, keep, has_minutes in split_specs(all_match_ids()):
        recovery_slice = recoveries[keep(recoveries)]
        possession_slice = possessions[keep(possessions)] if has_minutes else possessions.iloc[0:0]
        minutes_by_team = minutes[keep(minutes)].groupby("team")["minutes"].sum() if has_minutes else pd.Series(dtype=float)
        for team in sorted(possessions["team"].unique()):
            own = recovery_slice[recovery_slice["team"] == team]
            own_possessions = possession_slice[possession_slice["team"] == team]
            minutes_value = float(minutes_by_team.get(team, np.nan))
            metrics = team_metrics(own, own_possessions, how_types, has_minutes)
            if len(own) and minutes_value > 0:
                metrics["recoveries_per_90"] = (len(own) / minutes_value * 90, len(own))
            for metric, (value, n) in metrics.items():
                if not np.isnan(value):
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
    table = add_reference(pd.DataFrame(rows))
    match_mask = table["split_type"] == "match"
    labels = match_labels()
    table.loc[match_mask, "split_value"] = table.loc[match_mask, "split_value"].astype(int).map(labels)
    table = table[~(match_mask & (table["team"] != TEAM))].reset_index(drop=True)
    return table[
        ["split_type", "split_value", "team", "metric", "value", "n", "minutes", "mean_24", "median_24", "rank", "n_teams"]
    ]


def build_players(recoveries: pd.DataFrame) -> pd.DataFrame:
    england = recoveries[(recoveries["team"] == TEAM) & recoveries["period"].isin(REGULAR_PERIODS)]
    names = display_names()
    series = {
        "first_action": england["first_player"],
        "first_pass_receiver": england["first_pass_receiver"],
        "progressive_action": england["progressive_15s_players"].explode(),
        "final_third_entry": england["entry_15s_player"],
        "shooter": england["shooters_15s"].explode(),
    }
    frames = []
    for role in PLAYER_ROLES:
        counts = series[role].dropna().value_counts()
        total = int(counts.sum())
        frames.append(
            pd.DataFrame(
                {
                    "role": role,
                    "player": counts.index,
                    "display_name": [names.get(p, p.split()[-1]) for p in counts.index],
                    "count": counts.values,
                    "n": total,
                    "share": counts.values / total,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def build_consistency(summary: pd.DataFrame) -> pd.DataFrame:
    england = summary[summary["team"] == TEAM]
    overall = england[(england["split_type"] == "all") & (england["split_value"] == "regular_time")].set_index("metric")
    labels = sorted(match_labels().values())
    matches = england[england["split_type"] == "match"].set_index(["metric", "split_value"])
    rows = []
    for metric in CONSISTENCY_METRICS:
        value, mean = overall.loc[metric, "value"], overall.loc[metric, "mean_24"]
        metric_rows = []
        for label in labels:
            present = (metric, label) in matches.index
            match_value = matches.loc[(metric, label), "value"] if present else np.nan
            metric_rows.append(
                {
                    "metric": metric,
                    "match": label,
                    "value": match_value,
                    "n": int(matches.loc[(metric, label), "n"]) if present else 0,
                    "england_overall": value,
                    "mean_24": mean,
                    "same_side": bool(present and np.sign(match_value - mean) == np.sign(value - mean)),
                }
            )
        same = sum(r["same_side"] for r in metric_rows)
        with_value = sum(r["n"] > 0 for r in metric_rows)
        rows.extend({**r, "matches_same_side": same, "matches_with_value": with_value} for r in metric_rows)
    return pd.DataFrame(rows)


def recoveries_table(recoveries: pd.DataFrame) -> pd.DataFrame:
    table = recoveries.copy()
    for column in ("progressive_15s_players", "shooters_15s"):
        table[column] = table[column].map(lambda names: "|".join(n for n in names if n))
    leading = ["match_id", "period", "possession", "first_event_id", "team", "opponent", "stage", "game_state"]
    return table[leading + [c for c in table.columns if c not in leading]]


def hazard_times() -> pd.DataFrame:
    rows = []
    for match_id in all_match_ids():
        parts = match_parts(load_match(match_id))
        for position, part in enumerate(parts):
            if part["period"] not in REGULAR_PERIODS or not is_recovery(parts, position):
                continue
            following = parts[position + 1] if position + 1 < len(parts) else None
            owner_events = part["owner_events"]
            elapsed = live_elapsed(part["ordered"], part["first_owner"])
            end = possession_end(part, elapsed)
            restarts = [elapsed[e["id"]] for e in owner_events if is_own_restart_signal(e, part)]
            shots = [elapsed[e["id"]] for e in owner_events if e["type"]["name"] == "Shot"]
            entries = [
                elapsed[e["id"]]
                for e in owner_events
                if (point := controlled_point(e)) is not None and point[0] >= FINAL_THIRD_X
            ]
            open_until = max(min([end, *restarts]), 0.0)
            stop = max(min([open_until, *shots]), 0.0)
            lost = retention_outcome(part, following, elapsed, np.inf) == "lost_in_play"
            entered = bool(entries) and entries[0] <= stop
            shot = bool(shots) and shots[0] <= open_until
            from_outside = part["first_counted"]["location"][0] < FINAL_THIRD_X
            rows.append(
                {
                    "team": part["owner"],
                    "loss_time": stop,
                    "loss_event": lost,
                    "final_third_entry_time": (max(entries[0], 0.0) if entered else stop) if from_outside else np.nan,
                    "final_third_entry_event": entered and from_outside,
                    "shot_time": max(shots[0], 0.0) if shot else open_until,
                    "shot_event": shot,
                }
            )
    return pd.DataFrame(rows)


def poisson_interval(events: int, confidence: float = 0.95) -> tuple[float, float]:
    tail = (1 - confidence) / 2
    low = chi2.ppf(tail, 2 * events) / 2 if events else 0.0
    return float(low), float(chi2.ppf(1 - tail, 2 * events + 2) / 2)


def build_hazard() -> pd.DataFrame:
    times = hazard_times()
    groups = {OTHER_TEAMS_GROUP: times[times["team"] != TEAM], TEAM: times[times["team"] == TEAM]}
    rows = []
    for event in HAZARD_EVENTS:
        for group, data in groups.items():
            valid = data.dropna(subset=[f"{event}_time"])
            time, happened = valid[f"{event}_time"], valid[f"{event}_event"].astype(bool)
            for low, high in zip(HAZARD_EDGES, HAZARD_EDGES[1:]):
                inside = (time <= high) & ((time > low) if low else True)
                count = int((inside & happened).sum())
                exposure = float((time.clip(upper=high) - low).clip(lower=0).sum())
                ci_low, ci_high = poisson_interval(count)
                rows.append(
                    {
                        "event": event,
                        "group": group,
                        "bin_start": low,
                        "bin_end": high,
                        "recoveries": len(valid),
                        "at_risk_at_start": int((time > low).sum()) if low else len(valid),
                        "events": count,
                        "exposure_seconds": exposure,
                        "rate_per_100s": 100 * count / exposure if exposure else np.nan,
                        "ci_low_per_100s": 100 * ci_low / exposure if exposure else np.nan,
                        "ci_high_per_100s": 100 * ci_high / exposure if exposure else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def export() -> None:
    recoveries, possessions, minutes = build_tables()
    summary = build_summary(recoveries, possessions, minutes)
    hazard = build_hazard()
    hazard.to_csv(HAZARD_FILE, index=False)
    recoveries_table(recoveries).to_csv(RECOVERIES_FILE, index=False)
    summary.to_csv(SUMMARY_FILE, index=False)
    build_players(recoveries).to_csv(PLAYERS_FILE, index=False)
    build_consistency(summary).to_csv(CONSISTENCY_FILE, index=False)


if __name__ == "__main__":
    export()
