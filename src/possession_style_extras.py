import math
from collections.abc import Iterator

import numpy as np
import pandas as pd

from build_up import (
    FINE_POSITION_GROUPS,
    PROCESSED_DIR,
    RESTART_LOSS_TYPES,
    is_counted_location,
    is_long_wyscout,
    is_progressive,
    load_frames,
    load_match,
    loss_type,
    match_teams,
    shots_xg,
    split_possessions,
    stage_of,
    visible_polygon,
)
from download_data import all_match_ids
from england_positions import TEAM, surname
from possession_style import (
    DIRECTIONS,
    EXTRA_TIME_PERIODS,
    MIN_COMPARE_MINUTES,
    PASS_BANDS,
    POSSESSIONS_FILE,
    REGULAR_PERIODS,
    RESTART_PLAY_PATTERNS,
    START_THIRDS,
    add_reference,
    direction_of,
    is_restart_pass,
    shots_summary,
    third_of,
)

PLAYERS_FILE = PROCESSED_DIR / "possession_style_players.csv"
ZONES_FILE = PROCESSED_DIR / "possession_style_zones.csv"
ENDINGS_FILE = PROCESSED_DIR / "possession_style_endings.csv"
END_TYPES_FILE = PROCESSED_DIR / "possession_style_end_types.csv"
DIRECTION_THIRD_FILE = PROCESSED_DIR / "possession_style_direction_by_third.csv"
DIRECTION_THIRD_PLAYERS_FILE = PROCESSED_DIR / "possession_style_direction_by_third_players.csv"
PRESSURE_FILE = PROCESSED_DIR / "possession_style_pressure.csv"
CONE_FILE = PROCESSED_DIR / "possession_style_cone.csv"
CONE_RADIUS_YARDS = 20.0
CONE_HALF_ANGLE = math.radians(30.0)
GOAL_CENTRE = (120.0, 40.0)
CONE_SAMPLE_RADII = (4.0, 8.0, 12.0, 16.0, 20.0)
CONE_SAMPLE_ANGLES = tuple(math.radians(angle) for angle in range(-30, 31, 10))
PITCH_WIDTH = 80.0
PASS_SCOPES = ("all_passes", "open_play")
POOLED_TEAM = "tournament_pooled"
TOP_PASSERS = 3
LANE_EDGES_Y = (18.0, 30.0, 50.0, 62.0)
LANES = ("wide_left", "half_space_left", "centre", "half_space_right", "wide_right")
LONG_POSSESSION_PASSES = 10
POSSESSION_TYPES = ("10_plus", "rest")
RED_CARDS = ("Red Card", "Second Yellow")
PITCH_LENGTH = 120.0
END_TYPES = (
    "shot",
    "lost_own_third",
    "lost_middle_third",
    "lost_final_third",
    "conceded_restart",
    "own_restart",
    "period_end",
    "other",
)
LOST_END_TYPES = {"own": "lost_own_third", "middle": "lost_middle_third", "final": "lost_final_third"}
LOSS_RESTART_DETAILS = {**RESTART_LOSS_TYPES, "From Goal Kick": "goal_kick_conceded"}
OWN_RESTART_DETAILS = {
    pattern: pattern.removeprefix("From ").lower().replace(" ", "_")
    for pattern in RESTART_PLAY_PATTERNS
    if pattern != "From Kick Off"
}
PLAYER_SHARES = (
    "share_forward",
    "share_lateral",
    "share_backward",
    "share_short_sideways",
    "share_progressive",
    "share_long",
    "completion",
    "share_in_10plus_possessions",
    "passes_per_90",
)
NO_POSITION_GROUP = "unknown"


def position_group_of(position: str | None) -> str:
    if position is None:
        return NO_POSITION_GROUP
    return next((group for key, group in FINE_POSITION_GROUPS if key in position), NO_POSITION_GROUP)


def lane_name(y: float) -> str:
    return LANES[sum(y >= edge for edge in LANE_EDGES_Y)]


def clock_of(event: dict) -> float:
    return event["minute"] + event["second"] / 60


def period_bounds(events: list[dict]) -> dict[int, tuple[float, float]]:
    bounds: dict[int, tuple[float, float]] = {}
    for period in range(1, 5):
        starts = [e for e in events if e["type"]["name"] == "Half Start" and e["period"] == period]
        ends = [e for e in events if e["type"]["name"] == "Half End" and e["period"] == period]
        if starts and ends:
            bounds[period] = (clock_of(starts[0]), clock_of(ends[0]))
    return bounds


def player_intervals(events: list[dict]) -> dict[tuple[str, str], dict]:
    intervals: dict[tuple[str, str], dict] = {}
    for event in events:
        team = event["team"]["name"]
        kind = event["type"]["name"]
        if kind == "Starting XI":
            for entry in event["tactics"]["lineup"]:
                intervals[(team, entry["player"]["name"])] = {"on": (-1, 1, None), "off": None}
        elif kind == "Substitution":
            leaving = intervals.get((team, event["player"]["name"]))
            if leaving is not None and leaving["off"] is None:
                leaving["off"] = (event["index"], event["period"], clock_of(event))
            intervals[(team, event["substitution"]["replacement"]["name"])] = {
                "on": (event["index"], event["period"], clock_of(event)),
                "off": None,
            }
        elif kind in ("Foul Committed", "Bad Behaviour"):
            card = event.get(kind.lower().replace(" ", "_"), {}).get("card", {}).get("name")
            current = intervals.get((team, event["player"]["name"]))
            if card in RED_CARDS and current is not None and current["off"] is None:
                current["off"] = (event["index"], event["period"], clock_of(event))
    return intervals


def minutes_in_periods(interval: dict, bounds: dict[int, tuple[float, float]], periods: tuple[int, ...]) -> float:
    total = 0.0
    on_index, on_period, on_clock = interval["on"]
    off = interval["off"]
    for period in periods:
        if period not in bounds:
            continue
        begin, end = bounds[period]
        start = begin
        if period < on_period:
            continue
        if period == on_period and on_clock is not None:
            start = on_clock
        stop = end
        if off is not None:
            if period > off[1]:
                continue
            if period == off[1]:
                stop = off[2]
        total += max(0.0, min(stop, end) - max(start, begin))
    return total


def player_pass_row(match_id: int, event: dict, owner_passes: dict[tuple[int, int], int], stage: str) -> dict:
    details = event["pass"]
    start, end = event["location"][:2], details["end_location"][:2]
    length = details["length"]
    height = details["height"]["name"]
    completed = "outcome" not in details
    team = event["team"]["name"]
    owns = event["possession_team"]["name"] == team
    in_long_possession = owns and owner_passes[(event["period"], event["possession"])] >= LONG_POSSESSION_PASSES
    return {
        "match_id": match_id,
        "stage": stage,
        "team": team,
        "player": event["player"]["name"],
        "position": event.get("position", {}).get("name"),
        "recipient": details.get("recipient", {}).get("name"),
        "index": event["index"],
        "period": event["period"],
        "extra_time": event["period"] in EXTRA_TIME_PERIODS,
        "possession": event["possession"],
        "x": start[0],
        "y": start[1],
        "completed": completed,
        "direction": direction_of(details["angle"], length),
        "long_wyscout": is_long_wyscout(length, height),
        "progressive_wyscout": completed and details.get("type", {}).get("name") != "Throw-in" and is_progressive(start, end),
        "in_10plus_possession": in_long_possession,
        "possession_type": POSSESSION_TYPES[0] if in_long_possession else POSSESSION_TYPES[1],
    }


def owner_pass_counts(events: list[dict]) -> dict[tuple[int, int], int]:
    counts: dict[tuple[int, int], int] = {}
    for event in events:
        if event["type"]["name"] == "Pass" and event["team"]["name"] == event["possession_team"]["name"]:
            key = (event["period"], event["possession"])
            counts[key] = counts.get(key, 0) + 1
    return counts


def player_pass_table_for_match(match_id: int, events: list[dict], stage: str) -> tuple[list[dict], list[dict]]:
    counts = owner_pass_counts(events)
    pass_events = [e for e in events if e["type"]["name"] == "Pass"]
    pass_rows = [player_pass_row(match_id, e, counts, stage) for e in pass_events]
    bounds = period_bounds(events)
    interval_rows = []
    for (team, player), interval in player_intervals(events).items():
        off_index = interval["off"][0] if interval["off"] else None
        team_regular = [e["index"] for e in pass_events if e["team"]["name"] == team and e["period"] in REGULAR_PERIODS]
        on_index = interval["on"][0]
        team_passes_on = sum(1 for index in team_regular if index > on_index and (off_index is None or index < off_index))
        interval_rows.append(
            {
                "match_id": match_id,
                "team": team,
                "player": player,
                "minutes_regular": minutes_in_periods(interval, bounds, REGULAR_PERIODS),
                "minutes_extra_time": minutes_in_periods(interval, bounds, EXTRA_TIME_PERIODS),
                "team_passes_on_pitch": team_passes_on,
            }
        )
    return pass_rows, interval_rows


def build_player_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    stages = stage_of()
    pass_rows: list[dict] = []
    interval_rows: list[dict] = []
    for match_id in all_match_ids():
        events = load_match(match_id)
        passes, intervals = player_pass_table_for_match(match_id, events, stages[match_id])
        pass_rows.extend(passes)
        interval_rows.extend(intervals)
    return pd.DataFrame(pass_rows), pd.DataFrame(interval_rows)


def modal_group(positions: pd.Series) -> str:
    groups = positions.dropna().map(position_group_of)
    groups = groups[groups != NO_POSITION_GROUP]
    return groups.mode().iloc[0] if len(groups) else NO_POSITION_GROUP


def player_table(passes: pd.DataFrame, intervals: pd.DataFrame) -> pd.DataFrame:
    regular = passes[passes["period"].isin(REGULAR_PERIODS)]
    extra = passes[passes["extra_time"]]
    minutes = intervals.groupby(["team", "player"])[
        ["minutes_regular", "minutes_extra_time", "team_passes_on_pitch"]
    ].sum()
    received = regular[regular["completed"] & regular["recipient"].notna()].groupby(["team", "recipient"]).size()
    team_totals = regular.groupby("team").size()
    rows = []
    for (team, player), group in regular.groupby(["team", "player"]):
        n = len(group)
        total_minutes = float(minutes.loc[(team, player), "minutes_regular"]) if (team, player) in minutes.index else 0.0
        on_pitch = float(minutes.loc[(team, player), "team_passes_on_pitch"]) if (team, player) in minutes.index else np.nan
        row = {
            "team": team,
            "player": player,
            "position_group": modal_group(group["position"]),
            "minutes": total_minutes,
            "passes": n,
            "team_passes_total": int(team_totals[team]),
            "team_passes_on_pitch": on_pitch,
            "share_of_team_passes_on_pitch": n / on_pitch if on_pitch else np.nan,
            "share_of_team_passes_total": n / int(team_totals[team]),
            "completion": group["completed"].mean(),
            "share_progressive": group["progressive_wyscout"].mean(),
            "share_long": group["long_wyscout"].mean(),
            "share_in_10plus_possessions": group["in_10plus_possession"].mean(),
            "passes_received": int(received.get((team, player), 0)),
            "passes_per_90": n / total_minutes * 90 if total_minutes > 0 else np.nan,
            "extra_time_minutes": float(minutes.loc[(team, player), "minutes_extra_time"]) if (team, player) in minutes.index else 0.0,
            "extra_time_passes": int(((extra["team"] == team) & (extra["player"] == player)).sum()),
        }
        for direction in DIRECTIONS:
            row[f"share_{direction}"] = (group["direction"] == direction).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def add_group_reference(players: pd.DataFrame) -> pd.DataFrame:
    pool = players[(players["minutes"] >= MIN_COMPARE_MINUTES) & (players["position_group"] != NO_POSITION_GROUP)]
    grouped = pool.groupby("position_group")
    reference = pd.DataFrame({"n_group": grouped.size()})
    for metric in PLAYER_SHARES:
        reference[f"{metric}_group_mean"] = grouped[metric].mean()
        reference[f"{metric}_group_median"] = grouped[metric].median()
    england = players[(players["team"] == TEAM) & (players["minutes"] >= MIN_COMPARE_MINUTES)].copy()
    england = england.merge(reference, left_on="position_group", right_index=True, how="left")
    for metric in PLAYER_SHARES:
        ranks = []
        for _, row in england.iterrows():
            peers = pool.loc[pool["position_group"] == row["position_group"], metric]
            ranks.append(int((peers > row[metric]).sum()) + 1)
        england[f"{metric}_group_rank"] = ranks
    return england


def england_players(passes: pd.DataFrame, intervals: pd.DataFrame) -> pd.DataFrame:
    england = add_group_reference(player_table(passes, intervals))
    england["display_name"] = england["player"].map(surname)
    first = ["team", "player", "display_name", "position_group", "minutes", "n_group"]
    england = england.sort_values("passes", ascending=False)
    return england[first + [c for c in england.columns if c not in first]].reset_index(drop=True)


def zone_shares(passes: pd.DataFrame) -> pd.DataFrame:
    frame = passes.assign(
        third=passes["x"].map(third_of),
        lane=passes["y"].map(lane_name),
    )
    index = pd.MultiIndex.from_product([START_THIRDS, LANES], names=["third", "lane"])
    rows = []
    for possession_type in (*POSSESSION_TYPES, "all"):
        subset = frame if possession_type == "all" else frame[frame["possession_type"] == possession_type]
        counts = subset.groupby(["team", "third", "lane"]).size()
        for team in sorted(frame["team"].unique()):
            team_counts = counts.xs(team, level="team").reindex(index, fill_value=0) if team in counts.index.get_level_values(0) else pd.Series(0, index=index)
            total = team_counts.sum()
            for (third, lane), n in team_counts.items():
                rows.append(
                    {
                        "possession_type": possession_type,
                        "team": team,
                        "third": third,
                        "lane": lane,
                        "n_passes": int(n),
                        "share": n / total if total else np.nan,
                        "team_total_passes": int(total),
                    }
                )
    return pd.DataFrame(rows)


def zones_table(passes: pd.DataFrame) -> pd.DataFrame:
    regular = passes[passes["period"].isin(REGULAR_PERIODS)]
    by_team = zone_shares(regular)
    keys = ["possession_type", "third", "lane"]
    pooled_counts = by_team.groupby(keys)["n_passes"].sum()
    pooled_total = by_team.groupby("possession_type")["n_passes"].sum()
    pooled = (pooled_counts / pooled_counts.groupby("possession_type").transform("sum")).rename("pooled_share").reset_index()
    pooled["pooled_n_passes"] = pooled_counts.values
    reference = by_team.groupby(keys)["share"].agg(mean_24="mean", median_24="median", n_teams="size").reset_index()
    england = by_team[by_team["team"] == TEAM].rename(columns={"n_passes": "england_n_passes", "share": "england_share", "team_total_passes": "england_total_passes"})
    rank = by_team.assign(rank=by_team.groupby(keys)["share"].rank(ascending=False, method="min"))
    england = england.merge(rank.loc[rank["team"] == TEAM, keys + ["rank"]], on=keys)
    table = england.merge(pooled, on=keys).merge(reference, on=keys)
    table["pooled_total_passes"] = table["possession_type"].map(pooled_total)
    table["diff_vs_pooled_pp"] = (table["england_share"] - table["pooled_share"]) * 100
    table["diff_vs_mean_24_pp"] = (table["england_share"] - table["mean_24"]) * 100
    table["period_scope"] = "regular_time"
    table["third"] = pd.Categorical(table["third"], START_THIRDS, ordered=True)
    table["lane"] = pd.Categorical(table["lane"], LANES, ordered=True)
    table["possession_type"] = pd.Categorical(table["possession_type"], (*POSSESSION_TYPES, "all"), ordered=True)
    table = table.sort_values(["possession_type", "third", "lane"])
    columns = [
        "period_scope",
        "possession_type",
        "third",
        "lane",
        "england_n_passes",
        "england_total_passes",
        "england_share",
        "pooled_n_passes",
        "pooled_total_passes",
        "pooled_share",
        "diff_vs_pooled_pp",
        "mean_24",
        "median_24",
        "rank",
        "n_teams",
        "diff_vs_mean_24_pp",
    ]
    return table[columns].astype({"third": str, "lane": str, "possession_type": str}).reset_index(drop=True)


def classify_ending(part: list[dict], next_part: list[dict] | None, owner: str, opponent: str) -> tuple[str, str, float]:
    owner_events = [e for e in part if e["team"]["name"] == owner]
    if shots_summary(owner_events)[0]:
        return "shot", "shot", 0.0
    if next_part is None or next_part[0]["period"] != part[0]["period"]:
        return "period_end", "period_end", 0.0
    next_owner = next_part[0]["possession_team"]["name"]
    pattern = next_part[0]["play_pattern"]["name"]
    if next_owner == opponent:
        kind = loss_type(part, next_part, owner)
        if kind in ("injury_clearance", "drop_ball"):
            return "other", kind, 0.0
        if kind == "offside":
            return "conceded_restart", "offside", 0.0
        if kind != "open_play":
            return "conceded_restart", kind, 0.0
        if pattern in LOSS_RESTART_DETAILS:
            return "conceded_restart", LOSS_RESTART_DETAILS[pattern], 0.0
        if pattern == "From Kick Off":
            return "other", "kick_off", 0.0
        located = [e for e in next_part if e["team"]["name"] == opponent and is_counted_location(e)]
        if not located:
            return "other", "no_located_event", 0.0
        third = third_of(PITCH_LENGTH - located[0]["location"][0])
        return LOST_END_TYPES[third], "open_play", shots_xg(next_part, opponent)[1]
    if pattern in OWN_RESTART_DETAILS:
        return "own_restart", OWN_RESTART_DETAILS[pattern], 0.0
    return "other", "same_team_continues", 0.0


def end_rows_for_match(match_id: int, events: list[dict], teams: tuple[str, str]) -> list[dict]:
    parts: list[list[dict]] = []
    for _, chain in split_possessions(events):
        for period in sorted({e["period"] for e in chain}):
            parts.append(sorted((e for e in chain if e["period"] == period), key=lambda e: e["index"]))
    parts.sort(key=lambda part: part[0]["index"])
    rows = []
    for position, part in enumerate(parts):
        owner = part[0]["possession_team"]["name"]
        opponent = teams[0] if owner == teams[1] else teams[1]
        if not any(e["team"]["name"] == owner and is_counted_location(e) for e in part):
            continue
        next_part = parts[position + 1] if position + 1 < len(parts) else None
        end_type, detail, xg_against = classify_ending(part, next_part, owner, opponent)
        rows.append(
            {
                "match_id": match_id,
                "team": owner,
                "period": part[0]["period"],
                "possession": part[0]["possession"],
                "end_type": end_type,
                "end_detail": detail,
                "xg_against_after_open_play_loss": xg_against,
            }
        )
    return rows


def build_end_types() -> pd.DataFrame:
    teams = match_teams()
    rows: list[dict] = []
    for match_id in all_match_ids():
        rows.extend(end_rows_for_match(match_id, load_match(match_id), teams[match_id]))
    ends = pd.DataFrame(rows)
    possessions = pd.read_csv(POSSESSIONS_FILE)[
        ["match_id", "team", "opponent", "stage", "period", "possession", "extra_time", "start_third", "pass_band", "n_passes", "start_minute"]
    ]
    merged = possessions.merge(ends, on=["match_id", "team", "period", "possession"], how="left", validate="one_to_one")
    return merged


def ending_metrics(poss: pd.DataFrame) -> dict[str, tuple[float, int]]:
    n = len(poss)
    out: dict[str, tuple[float, int]] = {}
    if n == 0:
        return out
    for end_type in END_TYPES:
        out[f"share_end_{end_type}"] = ((poss["end_type"] == end_type).mean(), n)
    out["share_end_lost_open_play"] = (poss["end_type"].isin(LOST_END_TYPES.values()).mean(), n)
    losses = poss[poss["end_type"].isin(LOST_END_TYPES.values())]
    out["xg_against_after_open_play_loss_per_possession"] = (poss["xg_against_after_open_play_loss"].sum() / n, n)
    if len(losses):
        out["xg_against_after_open_play_loss_per_loss"] = (losses["xg_against_after_open_play_loss"].mean(), len(losses))
    return out


def endings_table(end_types: pd.DataFrame) -> pd.DataFrame:
    regular = end_types[~end_types["extra_time"]]
    specs = [("all", "regular_time", regular), ("all", "extra_time", end_types[end_types["extra_time"]])]
    specs += [("pass_band", band, regular[regular["pass_band"] == band]) for band in PASS_BANDS]
    specs += [("start_third", third, regular[regular["start_third"] == third]) for third in START_THIRDS]
    rows = []
    for split_type, split_value, subset in specs:
        for team, team_poss in subset.groupby("team"):
            for metric, (value, n) in ending_metrics(team_poss).items():
                if not np.isnan(value):
                    rows.append(
                        {
                            "split_type": split_type,
                            "split_value": split_value,
                            "team": team,
                            "metric": metric,
                            "value": float(value),
                            "n": int(n),
                            "minutes": np.nan,
                        }
                    )
    table = add_reference(pd.DataFrame(rows))
    table = table[table["team"] == TEAM].reset_index(drop=True)
    return table[["split_type", "split_value", "team", "metric", "value", "n", "mean_24", "median_24", "rank", "n_teams"]]


def cone_offsets(origin: list[float], point: list[float]) -> tuple[float, float]:
    to_goal = (GOAL_CENTRE[0] - origin[0], GOAL_CENTRE[1] - origin[1])
    to_point = (point[0] - origin[0], point[1] - origin[1])
    distance = math.hypot(*to_point)
    angle = math.atan2(to_goal[0] * to_point[1] - to_goal[1] * to_point[0], to_goal[0] * to_point[0] + to_goal[1] * to_point[1])
    return distance, angle


def in_forward_cone(origin: list[float], point: list[float]) -> bool:
    distance, angle = cone_offsets(origin, point)
    return distance <= CONE_RADIUS_YARDS and abs(angle) <= CONE_HALF_ANGLE


def opponents_in_cone(frame: dict, origin: list[float]) -> int:
    return sum(
        1
        for player in frame.get("freeze_frame", [])
        if not player["teammate"] and in_forward_cone(origin, player["location"])
    )


def cone_sample_points(origin: list[float]) -> np.ndarray:
    heading = math.atan2(GOAL_CENTRE[1] - origin[1], GOAL_CENTRE[0] - origin[0])
    points = np.array(
        [
            (origin[0] + radius * math.cos(heading + angle), origin[1] + radius * math.sin(heading + angle))
            for radius in CONE_SAMPLE_RADII
            for angle in CONE_SAMPLE_ANGLES
        ]
    )
    on_pitch = (points[:, 0] >= 0) & (points[:, 0] <= PITCH_LENGTH) & (points[:, 1] >= 0) & (points[:, 1] <= PITCH_WIDTH)
    return points[on_pitch]


def cone_visible_share(frame: dict, origin: list[float]) -> float:
    polygon = visible_polygon(frame)
    points = cone_sample_points(origin)
    if polygon is None or len(points) == 0:
        return np.nan
    return float(polygon.contains_points(points).mean())


def pass_detail_row(match_id: int, event: dict, frames: dict[str, dict]) -> dict:
    details = event["pass"]
    origin = event["location"][:2]
    frame = frames.get(event["id"])
    row = {
        "match_id": match_id,
        "team": event["team"]["name"],
        "period": event["period"],
        "index": event["index"],
        "event_id": event["id"],
        "player": event["player"]["name"],
        "position": event.get("position", {}).get("name"),
        "x": origin[0],
        "y": origin[1],
        "third": third_of(origin[0]),
        "direction": direction_of(details["angle"], details["length"]),
        "completed": "outcome" not in details,
        "under_pressure": bool(event.get("under_pressure", False)),
        "restart": is_restart_pass(event),
        "has_frame": frame is not None,
        "opponents_in_cone": np.nan,
        "cone_visible_share": np.nan,
    }
    if frame is not None:
        row["opponents_in_cone"] = opponents_in_cone(frame, origin)
        row["cone_visible_share"] = cone_visible_share(frame, origin)
    return row


def build_pass_detail() -> pd.DataFrame:
    rows: list[dict] = []
    for match_id in all_match_ids():
        frames = load_frames(match_id)
        for event in load_match(match_id):
            if event["type"]["name"] == "Pass":
                rows.append(pass_detail_row(match_id, event, frames))
    return pd.DataFrame(rows)


def scope_passes(detail: pd.DataFrame, scope: str) -> pd.DataFrame:
    regular = detail[detail["period"].isin(REGULAR_PERIODS)]
    return regular if scope == PASS_SCOPES[0] else regular[~regular["restart"]]


def split_cells(passes: pd.DataFrame) -> Iterator[tuple[str, str, pd.DataFrame]]:
    yield "all", "regular_time", passes
    for direction in DIRECTIONS:
        yield "direction", direction, passes[passes["direction"] == direction]
    for third in START_THIRDS:
        in_third = passes[passes["third"] == third]
        yield "third", third, in_third
        for direction in DIRECTIONS:
            yield "third_direction", f"{third}|{direction}", in_third[in_third["direction"] == direction]


def reference_table(rows: list[dict]) -> pd.DataFrame:
    table = add_reference(pd.DataFrame(rows))
    top = table.loc[table.groupby(["split_type", "split_value", "metric"])["value"].idxmax()]
    leaders = top.set_index(["split_type", "split_value", "metric"])
    keys = pd.MultiIndex.from_frame(table[["split_type", "split_value", "metric"]])
    table["leader_team"] = leaders["team"].reindex(keys).values
    table["leader_value"] = leaders["value"].reindex(keys).values
    return table


def metric_row(split_type: str, split_value: str, team: str, metric: str, value: float, n: int) -> dict:
    return {
        "split_type": split_type,
        "split_value": split_value,
        "team": team,
        "metric": metric,
        "value": float(value),
        "n": int(n),
        "minutes": np.nan,
    }


def england_reference_rows(table: pd.DataFrame, scope: str | None = None) -> pd.DataFrame:
    england = table[table["team"] == TEAM].reset_index(drop=True)
    if scope is not None:
        england.insert(0, "pass_scope", scope)
    return england


def direction_third_rows(passes: pd.DataFrame, team: str) -> list[dict]:
    rows: list[dict] = []
    team_total = len(passes)
    for split_type, split_value, cell in split_cells(passes):
        if split_type not in ("all", "third"):
            continue
        n = len(cell)
        if split_type == "third":
            rows.append(metric_row(split_type, split_value, team, "share_of_team_passes", n / team_total, team_total))
        for direction in DIRECTIONS:
            if n:
                rows.append(metric_row(split_type, split_value, team, f"share_direction_{direction}", (cell["direction"] == direction).mean(), n))
    return rows


def direction_by_third_table(detail: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for scope in PASS_SCOPES:
        passes = scope_passes(detail, scope)
        rows = [row for team, group in passes.groupby("team") for row in direction_third_rows(group, team)]
        parts.append(england_reference_rows(reference_table(rows), scope))
    table = pd.concat(parts, ignore_index=True)
    columns = ["pass_scope", "split_type", "split_value", "team", "metric", "value", "n", "mean_24", "median_24", "rank", "n_teams", "leader_team", "leader_value"]
    return table[columns]


def direction_by_third_players(detail: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scope in PASS_SCOPES:
        passes = scope_passes(detail, scope)
        england = passes[passes["team"] == TEAM]
        for third in START_THIRDS:
            in_third = england[england["third"] == third]
            ranked = in_third.groupby("player").size().sort_values(ascending=False, kind="stable").head(TOP_PASSERS)
            for place, (player, n) in enumerate(ranked.items(), start=1):
                own = in_third[in_third["player"] == player]
                row = {
                    "pass_scope": scope,
                    "third": third,
                    "place": place,
                    "player": player,
                    "display_name": surname(player),
                    "position_group": modal_group(own["position"]),
                    "passes": int(n),
                    "share_of_england_passes_in_third": n / len(in_third),
                    "team_passes_in_third": len(in_third),
                }
                for direction in DIRECTIONS:
                    row[f"share_{direction}"] = (own["direction"] == direction).mean()
                row["team_share_lateral"] = (in_third["direction"] == "lateral").mean()
                rows.append(row)
    return pd.DataFrame(rows)


def completion(cell: pd.DataFrame) -> float:
    return float(cell["completed"].mean())


def pressure_rows(passes: pd.DataFrame, team: str) -> list[dict]:
    rows: list[dict] = []
    for split_type, split_value, cell in split_cells(passes):
        n = len(cell)
        if n == 0:
            continue
        pressed = cell[cell["under_pressure"]]
        free = cell[~cell["under_pressure"]]
        rows.append(metric_row(split_type, split_value, team, "share_under_pressure", len(pressed) / n, n))
        if len(pressed):
            rows.append(metric_row(split_type, split_value, team, "completion_under_pressure", completion(pressed), len(pressed)))
        if len(free):
            rows.append(metric_row(split_type, split_value, team, "completion_not_under_pressure", completion(free), len(free)))
        if split_type in ("all", "third") and len(pressed):
            for direction in DIRECTIONS:
                rows.append(metric_row(split_type, split_value, team, f"share_direction_{direction}_under_pressure", (pressed["direction"] == direction).mean(), len(pressed)))
    return rows


def pressure_table(detail: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for scope in PASS_SCOPES:
        passes = scope_passes(detail, scope)
        rows = [row for team, group in passes.groupby("team") for row in pressure_rows(group, team)]
        parts.append(england_reference_rows(reference_table(rows), scope))
    table = pd.concat(parts, ignore_index=True)
    columns = ["pass_scope", "split_type", "split_value", "team", "metric", "value", "n", "mean_24", "median_24", "rank", "n_teams", "leader_team", "leader_value"]
    return table[columns]


def expected_frame_share(team_passes: pd.DataFrame, pooled_rates: pd.Series) -> float:
    cells = team_passes.groupby(["third", "direction"]).size()
    return float((cells * pooled_rates.reindex(cells.index)).sum() / cells.sum())


def cone_rows(passes: pd.DataFrame, team: str, pooled_rates: pd.Series) -> list[dict]:
    rows: list[dict] = []
    for split_type, split_value, cell in split_cells(passes):
        n = len(cell)
        if n == 0:
            continue
        framed = cell[cell["has_frame"]]
        rows.append(metric_row(split_type, split_value, team, "share_with_frame", len(framed) / n, n))
        if split_type == "all":
            rows.append(metric_row(split_type, split_value, team, "share_with_frame_expected_tournament_mix", expected_frame_share(cell, pooled_rates), n))
        if len(framed) == 0:
            continue
        counts = framed["opponents_in_cone"]
        rows.append(metric_row(split_type, split_value, team, "mean_opponents_in_cone", counts.mean(), len(framed)))
        rows.append(metric_row(split_type, split_value, team, "share_cone_0", (counts == 0).mean(), len(framed)))
        rows.append(metric_row(split_type, split_value, team, "share_cone_1", (counts == 1).mean(), len(framed)))
        rows.append(metric_row(split_type, split_value, team, "share_cone_2plus", (counts >= 2).mean(), len(framed)))
        visible = framed["cone_visible_share"].dropna()
        if len(visible):
            rows.append(metric_row(split_type, split_value, team, "mean_cone_visible_share", visible.mean(), len(visible)))
            rows.append(metric_row(split_type, split_value, team, "share_cone_fully_visible", (visible >= 1.0).mean(), len(visible)))
    return rows


def cone_table(detail: pd.DataFrame) -> pd.DataFrame:
    passes = scope_passes(detail, PASS_SCOPES[1])
    pooled_rates = passes.groupby(["third", "direction"])["has_frame"].mean()
    rows = [row for team, group in passes.groupby("team") for row in cone_rows(group, team, pooled_rates)]
    table = reference_table(rows)
    england = england_reference_rows(table)
    pooled = pd.DataFrame(cone_rows(passes, POOLED_TEAM, pooled_rates))
    combined = pd.concat([england, pooled], ignore_index=True)
    columns = ["split_type", "split_value", "team", "metric", "value", "n", "mean_24", "median_24", "rank", "n_teams", "leader_team", "leader_value"]
    return combined[columns]


def reconcile_with_passes_file(detail: pd.DataFrame, passes_file: pd.DataFrame) -> pd.DataFrame:
    keys = ["match_id", "team", "period", "direction"]
    mine = detail.groupby(keys).size().rename("detail_n")
    theirs = passes_file.groupby(keys).size().rename("file_n")
    joined = pd.concat([mine, theirs], axis=1).fillna(0)
    return joined[joined["detail_n"] != joined["file_n"]]


def direction_share_sums(detail: pd.DataFrame) -> pd.Series:
    passes = scope_passes(detail, PASS_SCOPES[0])
    shares = passes.groupby(["team", "third"])["direction"].value_counts(normalize=True).unstack(fill_value=0.0)
    return shares[list(DIRECTIONS)].sum(axis=1)


def hand_check_pass(detail: pd.DataFrame, min_opponents: int = 2) -> dict:
    england = scope_passes(detail, PASS_SCOPES[1])
    england = england[(england["team"] == TEAM) & england["has_frame"] & (england["direction"] == "lateral")]
    chosen = england[england["opponents_in_cone"] >= min_opponents].iloc[0]
    frames = load_frames(int(chosen["match_id"]))
    frame = frames[chosen["event_id"]]
    origin = [float(chosen["x"]), float(chosen["y"])]
    opponents = []
    for player in frame["freeze_frame"]:
        if player["teammate"]:
            continue
        distance, angle = cone_offsets(origin, player["location"])
        opponents.append(
            {
                "location": player["location"],
                "keeper": player["keeper"],
                "distance": distance,
                "angle_degrees": math.degrees(angle),
                "in_cone": in_forward_cone(origin, player["location"]),
            }
        )
    return {"row": chosen.to_dict(), "frame": frame, "origin": origin, "opponents": opponents}


def cone_sanity(detail: pd.DataFrame) -> dict[str, float]:
    framed = detail[detail["has_frame"]]
    matched = 0
    actor_offsets: list[float] = []
    opponent_keeper_x: list[float] = []
    for match_id, group in framed.groupby("match_id"):
        frames = load_frames(int(match_id))
        for event_id, x, y in zip(group["event_id"], group["x"], group["y"]):
            players = frames[event_id]["freeze_frame"]
            actors = [p for p in players if p.get("actor")]
            if len(actors) == 1:
                actor_offsets.append(math.hypot(actors[0]["location"][0] - x, actors[0]["location"][1] - y))
            opponent_keeper_x.extend(p["location"][0] for p in players if p["keeper"] and not p["teammate"])
            matched += 1
    offsets = np.array(actor_offsets)
    return {
        "framed_passes": matched,
        "share_actor_within_0_5_yd_of_event_location": float((offsets < 0.5).mean()),
        "max_actor_offset_yd": float(offsets.max()),
        "median_opponent_keeper_x": float(np.median(opponent_keeper_x)),
    }


def export() -> None:
    passes, intervals = build_player_tables()
    england_players(passes, intervals).to_csv(PLAYERS_FILE, index=False)
    zones_table(passes).to_csv(ZONES_FILE, index=False)
    end_types = build_end_types()
    end_types.to_csv(END_TYPES_FILE, index=False)
    endings_table(end_types).to_csv(ENDINGS_FILE, index=False)
    detail = build_pass_detail()
    direction_by_third_table(detail).to_csv(DIRECTION_THIRD_FILE, index=False)
    direction_by_third_players(detail).to_csv(DIRECTION_THIRD_PLAYERS_FILE, index=False)
    pressure_table(detail).to_csv(PRESSURE_FILE, index=False)
    cone_table(detail).to_csv(CONE_FILE, index=False)


if __name__ == "__main__":
    export()
