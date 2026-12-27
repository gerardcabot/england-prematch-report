import json
from collections import defaultdict
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from build_up import (
    PROCESSED_DIR,
    FINAL_THIRD_X,
    is_progressive,
    load_match,
    match_teams,
    stage_of,
)
from download_data import MATCHES_FILE, all_match_ids, england_match_ids
from england_positions import TEAM, load_events, surname, tag_actions
from match_timeline import goal_diff_before, goal_events, state_of
from possession_style import (
    EXTRA_TIME_PERIODS,
    GAME_STATES,
    MIN_COMPARE_MINUTES,
    PASSES_FILE as PASSES_FILE,
    REGULAR_PERIODS,
    RESTART_PASS_TYPES,
    STAGES,
    add_reference,
    state_minutes,
    third_of,
)
from possession_style_extras import (
    LANES,
    NO_POSITION_GROUP,
    lane_name,
    minutes_in_periods,
    modal_group,
    period_bounds,
    player_intervals,
)

ACTIONS_FILE = PROCESSED_DIR / "central_circulation_actions.csv"
SUMMARY_FILE = PROCESSED_DIR / "central_circulation_summary.csv"
PAIRS_FILE = PROCESSED_DIR / "central_circulation_pairs.csv"
NODES_FILE = PROCESSED_DIR / "central_circulation_nodes.csv"
PROGRESSORS_FILE = PROCESSED_DIR / "central_circulation_progressors.csv"
CONSISTENCY_FILE = PROCESSED_DIR / "central_circulation_consistency.csv"
MIDDLE = "middle"
THIRDS = ("own", "middle", "final")
KINDS = ("pass", "carry")
METHODS = ("all", "pass", "carry")
FORMATIONS = ("all", "4231", "3421")
MIN_PAIR_PASSES = 3
TOP_EDGES = 10
MATCH_PRESENCE_PASSES = 3
THROW_IN = "Throw-in"
PROGRESSIVE_KINDS = ("passes", "carries", "total")
STAGE_NAMES = STAGES
Key = tuple[str, int, int]


def is_entry(start_x: float, end_x: float, completed: bool) -> bool:
    return completed and start_x < FINAL_THIRD_X <= end_x


def action_row(match_id: int, event: dict, stage: str, opponent: str, goals: list[dict]) -> dict:
    kind = KINDS[0] if event["type"]["name"] == "Pass" else KINDS[1]
    details = event[kind]
    start, end = event["location"][:2], details["end_location"][:2]
    completed = kind == KINDS[1] or "outcome" not in details
    pass_type = details.get("type", {}).get("name") if kind == KINDS[0] else None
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
        "kind": kind,
        "player": event["player"]["name"],
        "position": event.get("position", {}).get("name"),
        "recipient": details.get("recipient", {}).get("name") if kind == KINDS[0] else None,
        "restart": pass_type in RESTART_PASS_TYPES,
        "x": start[0],
        "y": start[1],
        "end_x": end[0],
        "end_y": end[1],
        "origin_third": third_of(start[0]),
        "origin_lane": lane_name(start[1]),
        "end_lane": lane_name(end[1]),
        "completed": completed,
        "switch": kind == KINDS[0] and bool(details.get("switch", False)),
        "attempted_final": start[0] < FINAL_THIRD_X <= end[0],
        "entry": is_entry(start[0], end[0], completed),
        "progressive": completed and pass_type != THROW_IN and is_progressive(start, end),
    }


def match_actions(match_id: int, events: list[dict], stage: str, sides: dict[str, tuple[str, list[dict]]]) -> list[dict]:
    rows = []
    for event in events:
        if event["type"]["name"] not in ("Pass", "Carry") or "location" not in event:
            continue
        opponent, goals = sides[event["team"]["name"]]
        rows.append(action_row(match_id, event, stage, opponent, goals))
    entry_indexes: dict[Key, list[int]] = defaultdict(list)
    for row in rows:
        if row["entry"]:
            entry_indexes[(row["team"], row["period"], row["possession"])].append(row["index"])
    shot_indexes: dict[Key, list[int]] = defaultdict(list)
    for event in events:
        if event["type"]["name"] == "Shot":
            shot_indexes[(event["team"]["name"], event["period"], event["possession"])].append(event["index"])
    for row in rows:
        key = (row["team"], row["period"], row["possession"])
        row["followed_by_entry"] = any(i >= row["index"] for i in entry_indexes.get(key, ()))
        row["shot_after"] = any(i > row["index"] for i in shot_indexes.get(key, ()))
    return rows


def build_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    teams = match_teams()
    stages = stage_of()
    action_rows: list[dict] = []
    minute_rows: list[dict] = []
    player_minute_rows: list[dict] = []
    for match_id in all_match_ids():
        events = load_match(match_id)
        sides = {team: (opponent, goal_events(events, team)) for team, opponent in zip(teams[match_id], reversed(teams[match_id]))}
        action_rows.extend(match_actions(match_id, events, stages[match_id], sides))
        for team, (_, goals) in sides.items():
            for row in state_minutes(events, goals):
                minute_rows.append({"match_id": match_id, "team": team, "stage": stages[match_id], **row})
        bounds = period_bounds(events)
        for (team, player), interval in player_intervals(events).items():
            player_minute_rows.append(
                {
                    "match_id": match_id,
                    "team": team,
                    "player": player,
                    "minutes": minutes_in_periods(interval, bounds, REGULAR_PERIODS),
                }
            )
    return pd.DataFrame(action_rows), pd.DataFrame(minute_rows), pd.DataFrame(player_minute_rows)


def put(out: dict[str, tuple[float, int]], name: str, values: pd.Series) -> None:
    if len(values):
        out[name] = (float(values.mean()), len(values))


def possession_shot_share(entries: pd.DataFrame) -> pd.Series:
    return entries.groupby(["match_id", "period", "possession"])["shot_after"].any()


def team_metrics(team_actions: pd.DataFrame) -> dict[str, tuple[float, int]]:
    out: dict[str, tuple[float, int]] = {}
    middle = team_actions[team_actions["origin_third"] == MIDDLE]
    passes = middle[middle["kind"] == KINDS[0]]
    carries = middle[middle["kind"] == KINDS[1]]
    cells = {METHODS[0]: middle, METHODS[1]: passes, METHODS[2]: carries}
    put(out, "share_of_actions_in_middle_third", team_actions["origin_third"] == MIDDLE)
    for method, cell in cells.items():
        for lane in LANES:
            put(out, f"share_{method}_origin_lane_{lane}", cell["origin_lane"] == lane)
    put(out, "pass_completion_middle", passes["completed"])
    put(out, "followed_entry_middle", middle["followed_by_entry"])
    for lane in LANES:
        put(out, f"pass_completion_origin_lane_{lane}", passes.loc[passes["origin_lane"] == lane, "completed"])
        put(out, f"followed_entry_origin_lane_{lane}", middle.loc[middle["origin_lane"] == lane, "followed_by_entry"])
    entries = middle[middle["entry"]]
    for method, cell in cells.items():
        put(out, f"entry_share_{method}", cell["entry"])
        method_entries = cell[cell["entry"]]
        for lane in LANES:
            put(out, f"entry_end_lane_share_{method}_{lane}", method_entries["end_lane"] == lane)
        put(out, f"entry_possession_shot_share_{method}", possession_shot_share(method_entries))
    for method in METHODS[1:]:
        put(out, f"entry_method_share_{method}", entries["kind"] == method)
    attempts = passes[passes["attempted_final"]]
    put(out, "final_third_attempt_share_pass", passes["attempted_final"])
    put(out, "final_third_attempt_completion_pass", attempts["completed"])
    for lane in LANES:
        put(out, f"final_third_attempt_completion_end_lane_{lane}", attempts.loc[attempts["end_lane"] == lane, "completed"])
        put(out, f"entry_possession_shot_share_end_lane_{lane}", possession_shot_share(entries[entries["end_lane"] == lane]))
    all_passes = team_actions[team_actions["kind"] == KINDS[0]]
    put(out, "share_switch_all", all_passes["switch"])
    put(out, "completion_switch_all", all_passes.loc[all_passes["switch"], "completed"])
    for third in THIRDS:
        cell = all_passes[all_passes["origin_third"] == third]
        switches = cell[cell["switch"]]
        put(out, f"share_switch_origin_{third}", cell["switch"])
        put(out, f"completion_switch_origin_{third}", switches["completed"])
        if third != THIRDS[2]:
            put(out, f"switch_followed_entry_origin_{third}", switches["followed_by_entry"])
            put(out, f"nonswitch_followed_entry_origin_{third}", cell.loc[~cell["switch"], "followed_by_entry"])
    return out


def split_specs(match_ids: list[int]) -> list[tuple[str, str, Callable]]:
    regular = lambda d: d["period"].isin(REGULAR_PERIODS)
    specs = [
        ("all", "regular_time", regular),
        ("all", "extra_time", lambda d: d["period"].isin(EXTRA_TIME_PERIODS)),
    ]
    for state in GAME_STATES:
        specs.append(("game_state", state, lambda d, s=state: regular(d) & (d["state"] == s)))
    for stage in STAGE_NAMES:
        specs.append(("stage", stage, lambda d, s=stage: regular(d) & (d["stage"] == s)))
    for match_id in match_ids:
        specs.append(("match", str(match_id), lambda d, m=match_id: regular(d) & (d["match_id"] == m)))
    return specs


def rows_for_spec(split_type: str, split_value: str, keep: Callable, actions: pd.DataFrame, minutes: pd.DataFrame) -> list[dict]:
    actions_view = actions.assign(state=actions["game_state"])
    minutes_view = minutes.assign(state=minutes["game_state"])
    actions_slice = actions_view[keep(actions_view)]
    minutes_by_team = minutes_view[keep(minutes_view)].groupby("team")["minutes"].sum()
    rows = []
    for team, team_actions in actions_slice.groupby("team"):
        minutes_value = float(minutes_by_team.get(team, np.nan))
        for metric, (value, n) in team_metrics(team_actions).items():
            if not np.isnan(value):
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


def build_summary(actions: pd.DataFrame, minutes: pd.DataFrame) -> pd.DataFrame:
    matches = json.loads(MATCHES_FILE.read_text(encoding="utf-8"))
    labels = {
        m["match_id"]: f"{m['match_date']} {m['away_team']['away_team_name'] if m['home_team']['home_team_name'] == TEAM else m['home_team']['home_team_name']}"
        for m in matches
        if TEAM in (m["home_team"]["home_team_name"], m["away_team"]["away_team_name"])
    }
    rows: list[dict] = []
    for split_type, split_value, keep in split_specs([m["match_id"] for m in matches]):
        rows.extend(rows_for_spec(split_type, split_value, keep, actions, minutes))
    table = add_reference(pd.DataFrame(rows))
    match_mask = table["split_type"] == "match"
    table.loc[match_mask, "split_value"] = table.loc[match_mask, "split_value"].astype(int).map(labels)
    table = table[~(match_mask & (table["team"] != TEAM))].reset_index(drop=True)
    return table[["split_type", "split_value", "team", "metric", "value", "n", "minutes", "mean_24", "median_24", "rank", "n_teams"]]


def consistency_table(summary: pd.DataFrame) -> pd.DataFrame:
    england = summary[summary["team"] == TEAM]
    overall = england[(england["split_type"] == "all") & (england["split_value"] == "regular_time")].set_index("metric")
    per_match = england[england["split_type"] == "match"]
    rows = []
    for metric, reference in overall.iterrows():
        matches = per_match[per_match["metric"] == metric]
        direction = np.sign(reference["value"] - reference["mean_24"])
        same = int((np.sign(matches["value"] - reference["mean_24"]) == direction).sum()) if direction != 0 else 0
        rows.append(
            {
                "metric": metric,
                "england_value": reference["value"],
                "mean_24": reference["mean_24"],
                "median_24": reference["median_24"],
                "rank": reference["rank"],
                "n_teams": reference["n_teams"],
                "n": reference["n"],
                "direction_vs_mean": {1.0: "above", -1.0: "below", 0.0: "equal"}[float(direction)],
                "matches_same_direction": same,
                "matches_with_data": len(matches),
                "min_n_in_match": int(matches["n"].min()) if len(matches) else 0,
            }
        )
    return pd.DataFrame(rows)


def england_actions(actions: pd.DataFrame) -> pd.DataFrame:
    england = actions[actions["team"] == TEAM].copy()
    formations = pd.concat(
        [
            tag_actions(load_events(match_id))[["match_id", "index", "active_formation"]]
            for match_id in england_match_ids()
        ]
    )
    england = england.merge(formations, on=["match_id", "index"], how="left")
    england["display_name"] = england["player"].map(surname)
    england["recipient_name"] = england["recipient"].map(lambda name: surname(name) if isinstance(name, str) else None)
    return england


def middle_completed_passes(england: pd.DataFrame) -> pd.DataFrame:
    return england[
        england["period"].isin(REGULAR_PERIODS)
        & (england["kind"] == KINDS[0])
        & (england["origin_third"] == MIDDLE)
        & england["completed"]
    ]


def formation_slice(frame: pd.DataFrame, formation: str) -> pd.DataFrame:
    return frame if formation == FORMATIONS[0] else frame[frame["active_formation"] == formation]


def pair_table(england: pd.DataFrame) -> pd.DataFrame:
    completed = middle_completed_passes(england)
    frames = []
    for formation in FORMATIONS:
        cell = formation_slice(completed, formation)
        total = len(cell)
        pairs = cell[cell["recipient"].notna()]
        per_match = pairs.groupby(["player", "recipient", "match_id"]).size().rename("count").reset_index()
        grouped = per_match.groupby(["player", "recipient"])["count"]
        table = pd.DataFrame(
            {
                "n_passes": grouped.sum(),
                "matches_present": grouped.size(),
                "matches_with_3_plus": grouped.apply(lambda counts: int((counts >= MATCH_PRESENCE_PASSES).sum())),
            }
        ).reset_index()
        table = table[table["n_passes"] >= MIN_PAIR_PASSES].copy()
        table.insert(0, "formation", formation)
        table["passer"] = table["player"].map(surname)
        table["recipient_name"] = table["recipient"].map(surname)
        table["n_middle_completed_total"] = total
        table["share_of_middle_completed"] = table["n_passes"] / total
        table["formation_matches"] = cell["match_id"].nunique()
        frames.append(table.sort_values("n_passes", ascending=False))
    result = pd.concat(frames, ignore_index=True)
    result = result.rename(columns={"player": "passer_full", "recipient": "recipient_full"})
    return result[
        [
            "formation",
            "passer_full",
            "recipient_full",
            "passer",
            "recipient_name",
            "n_passes",
            "share_of_middle_completed",
            "n_middle_completed_total",
            "matches_present",
            "matches_with_3_plus",
            "formation_matches",
        ]
    ]


def node_table(england: pd.DataFrame) -> pd.DataFrame:
    middle = england[
        england["period"].isin(REGULAR_PERIODS) & (england["kind"] == KINDS[0]) & (england["origin_third"] == MIDDLE)
    ]
    frames = []
    for formation in FORMATIONS:
        cell = formation_slice(middle, formation)
        grouped = cell.groupby(["player", "display_name"]).agg(x=("x", "mean"), y=("y", "mean"), n_passes=("x", "size")).reset_index()
        grouped.insert(0, "formation", formation)
        frames.append(grouped.sort_values("n_passes", ascending=False))
    return pd.concat(frames, ignore_index=True)


def progressor_table(actions: pd.DataFrame, player_minutes: pd.DataFrame) -> pd.DataFrame:
    regular = actions[actions["period"].isin(REGULAR_PERIODS)]
    progressive = regular[(regular["origin_third"] == MIDDLE) & regular["progressive"]]
    counts = (
        progressive.groupby(["team", "player", "kind"]).size().unstack("kind", fill_value=0).reindex(columns=list(KINDS), fill_value=0)
    )
    counts.columns = ["passes", "carries"]
    counts["total"] = counts["passes"] + counts["carries"]
    minutes = player_minutes.groupby(["team", "player"])["minutes"].sum()
    matches_played = player_minutes[player_minutes["minutes"] > 0].groupby(["team", "player"])["match_id"].nunique()
    matches_with = progressive.groupby(["team", "player"])["match_id"].nunique()
    players = pd.DataFrame({"minutes": minutes}).join(counts).join(matches_played.rename("matches_played")).join(matches_with.rename("matches_with_progressive"))
    players[["passes", "carries", "total", "matches_with_progressive"]] = players[
        ["passes", "carries", "total", "matches_with_progressive"]
    ].fillna(0).astype(int)
    group_of = (
        regular[regular["kind"] == KINDS[0]].groupby(["team", "player"])["position"].apply(modal_group)
    )
    players["position_group"] = group_of.reindex(players.index).fillna(NO_POSITION_GROUP)
    team_totals = players.groupby("team")[["passes", "carries", "total"]].transform("sum")
    for kind in PROGRESSIVE_KINDS:
        players[f"share_of_team_{kind}"] = players[kind] / team_totals[kind]
        players[f"{kind}_per_90"] = players[kind] / players["minutes"] * 90
    players = players.reset_index()
    pool = players[(players["minutes"] >= MIN_COMPARE_MINUTES) & (players["position_group"] != NO_POSITION_GROUP)]
    england = players[(players["team"] == TEAM) & (players["minutes"] >= MIN_COMPARE_MINUTES)].copy()
    england["n_group"] = england["position_group"].map(pool.groupby("position_group").size())
    metrics = [f"{prefix}{kind}{suffix}" for kind in PROGRESSIVE_KINDS for prefix, suffix in (("share_of_team_", ""), ("", "_per_90"))]
    for metric in metrics:
        peers = pool.groupby("position_group")[metric]
        england[f"{metric}_group_mean"] = england["position_group"].map(peers.mean())
        england[f"{metric}_group_median"] = england["position_group"].map(peers.median())
        england[f"{metric}_group_rank"] = [
            int((pool.loc[pool["position_group"] == row.position_group, metric] > getattr(row, metric)).sum()) + 1
            for row in england.itertuples()
        ]
    england["display_name"] = england["player"].map(surname)
    first = ["team", "player", "display_name", "position_group", "minutes", "n_group", "matches_played", "matches_with_progressive"]
    england = england.sort_values("total", ascending=False)
    return england[first + [c for c in england.columns if c not in first]].reset_index(drop=True)


def sanity_checks(actions: pd.DataFrame, summary: pd.DataFrame, passes_file: Path) -> dict[str, object]:
    passes = pd.read_csv(passes_file)
    regular_passes = passes[passes["period"].isin(REGULAR_PERIODS) & (passes["x"] >= 40) & (passes["x"] < FINAL_THIRD_X)]
    reference = regular_passes.groupby("team").size()
    mine = actions[
        actions["period"].isin(REGULAR_PERIODS) & (actions["kind"] == KINDS[0]) & (actions["origin_third"] == MIDDLE)
    ].groupby("team").size()
    england = summary[(summary["team"] == TEAM) & (summary["split_type"] == "all") & (summary["split_value"] == "regular_time")]
    lane_sums = {
        method: float(england[england["metric"].isin([f"share_{method}_origin_lane_{lane}" for lane in LANES])]["value"].sum())
        for method in METHODS
    }
    end_lane_sums = {
        method: float(england[england["metric"].isin([f"entry_end_lane_share_{method}_{lane}" for lane in LANES])]["value"].sum())
        for method in METHODS
    }
    return {
        "middle_passes_reconcile_all_teams": bool((reference.sort_index() == mine.sort_index()).all()),
        "england_middle_passes": int(mine[TEAM]),
        "origin_lane_share_sums": lane_sums,
        "entry_end_lane_share_sums": end_lane_sums,
    }


def export() -> None:
    actions, minutes, player_minutes = build_tables()
    summary = build_summary(actions, minutes)
    england = england_actions(actions)
    england.to_csv(ACTIONS_FILE, index=False)
    summary.to_csv(SUMMARY_FILE, index=False)
    pair_table(england).to_csv(PAIRS_FILE, index=False)
    node_table(england).to_csv(NODES_FILE, index=False)
    progressor_table(actions, player_minutes).to_csv(PROGRESSORS_FILE, index=False)
    consistency_table(summary).to_csv(CONSISTENCY_FILE, index=False)


if __name__ == "__main__":
    export()
