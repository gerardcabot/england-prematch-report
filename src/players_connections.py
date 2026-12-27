import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import combinations

import numpy as np
import pandas as pd

from build_up import PROCESSED_DIR, is_progressive, load_frames, timestamp_seconds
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
from england_positions import TEAM
from final_third_attack_360 import frame_has_valid_perspective
from match_timeline import goal_diff_before, goal_events, state_of
from players_common import (
    CORE_MINUTES,
    EXTRA_TIME_PERIODS,
    GROUP_STAGE,
    MIN_MINUTES,
    REGULAR_PERIODS,
    Match,
    chance_check,
    evaluate_metric,
    load_matches,
    peer_distribution,
    peer_standouts,
    per_match_ratio,
    player_minutes,
    pooled_shares,
)
from possession_style import is_restart_pass

BLOCK = "connections"
FINAL_THIRD_X = 80.0
EXCLUDED_PASS_OUTCOMES = frozenset({"Unknown", "Injury Clearance"})
STATE_LABELS = {"winning": "leading", "drawing": "level", "losing": "trailing"}


def output_file(name: str) -> str:
    return str(PROCESSED_DIR / f"players_{BLOCK}_{name}.csv")


def is_open_pass(event: dict) -> bool:
    return event["type"]["name"] == "Pass" and not is_restart_pass(event)


def outcome_of(event: dict) -> str | None:
    return event["pass"].get("outcome", {}).get("name")


def is_completed_open_pass(event: dict) -> bool:
    return is_open_pass(event) and outcome_of(event) is None


def is_progressive_attempt(event: dict) -> bool:
    return (
        is_open_pass(event)
        and outcome_of(event) not in EXCLUDED_PASS_OUTCOMES
        and is_progressive(event["location"][:2], event["pass"]["end_location"][:2])
    )


def is_progressive_pass(event: dict) -> bool:
    return is_progressive_attempt(event) and outcome_of(event) is None


def is_progressive_carry(event: dict) -> bool:
    return event["type"]["name"] == "Carry" and is_progressive(event["location"][:2], event["carry"]["end_location"][:2])


def is_deep_progression(event: dict) -> bool:
    if is_completed_open_pass(event):
        end = event["pass"]["end_location"]
    elif event["type"]["name"] == "Carry":
        end = event["carry"]["end_location"]
    else:
        return False
    return event["location"][0] < FINAL_THIRD_X <= end[0]


@dataclass(frozen=True)
class Receipt:
    usable: bool
    between: bool
    between_sens: bool
    visible: float
    distance: float


def nearest_opponent(frame: dict, origin: list[float]) -> float:
    distances = [
        math.hypot(p["location"][0] - origin[0], p["location"][1] - origin[1])
        for p in frame["freeze_frame"]
        if not p["teammate"]
    ]
    return min(distances, default=np.nan)


def is_zone_receipt(event: dict, by_id: dict[str, dict]) -> bool:
    if event["type"]["name"] != "Ball Receipt*" or "outcome" in event.get("ball_receipt", {}):
        return False
    if not RECEIPT_X_RANGE[0] <= event["location"][0] < RECEIPT_X_RANGE[1]:
        return False
    source = related_pass(event, by_id)
    return source is None or not is_restart_pass(source)


def describe_receipt(event: dict, frame: dict | None) -> Receipt:
    if frame is None or not frame_has_valid_perspective(event, frame):
        return Receipt(False, False, False, np.nan, np.nan)
    origin = event["location"][:2]
    ahead, behind = neighbours_ahead_behind(frame, (origin[0], origin[1]))
    return Receipt(
        True,
        ahead >= BETWEEN_MAIN_MIN and behind >= BETWEEN_MAIN_MIN,
        ahead >= BETWEEN_SENS_MIN and behind >= BETWEEN_SENS_MIN,
        visible_share(frame, disc_points((origin[0], origin[1]), NEIGHBOUR_RADIUS)),
        nearest_opponent(frame, origin),
    )


def receipt_index(matches: list[Match]) -> dict[str, Receipt]:
    index = {}
    for match in matches:
        frames = load_frames(match.match_id)
        by_id = {e["id"]: e for e in match.events}
        for event in match.events:
            if is_zone_receipt(event, by_id):
                index[event["id"]] = describe_receipt(event, frames.get(event["id"]))
    return index


def as_recipient(match: Match) -> Match:
    events = [
        {**e, "player": e["pass"]["recipient"]}
        for e in match.events
        if is_progressive_pass(e) and "recipient" in e["pass"]
    ]
    return replace(match, events=events)


Builder = Callable[[list[Match], tuple[int, ...]], pd.DataFrame]


@dataclass(frozen=True)
class Metric:
    name: str
    kind: str
    build: Builder
    proportion: bool = True
    is_360: bool = False


def ratio_builder(
    numerator: Callable[[dict], bool], denominator: Callable[[dict], bool], own: bool
) -> Builder:
    def build(matches: list[Match], periods: tuple[int, ...]) -> pd.DataFrame:
        return per_match_ratio(matches, numerator, denominator, own, periods=periods)

    return build


def metrics_of(receipts: dict[str, Receipt]) -> list[Metric]:
    def flag(attribute: str) -> Callable[[dict], bool]:
        return lambda e: e["id"] in receipts and bool(getattr(receipts[e["id"]], attribute))

    def has_distance(event: dict) -> bool:
        return event["id"] in receipts and not np.isnan(receipts[event["id"]].distance)

    def recipient_share(matches: list[Match], periods: tuple[int, ...]) -> pd.DataFrame:
        flipped = [as_recipient(m) for m in matches]
        return per_match_ratio(flipped, is_progressive_pass, is_progressive_pass, False, periods=periods)

    def distance(matches: list[Match], periods: tuple[int, ...]) -> pd.DataFrame:
        return per_match_ratio(
            matches, has_distance, has_distance, True, weight=lambda e: receipts[e["id"]].distance, periods=periods
        )

    return [
        Metric("progressive_pass_share", "share", ratio_builder(is_progressive_pass, is_progressive_pass, False)),
        Metric("progressive_carry_share", "share", ratio_builder(is_progressive_carry, is_progressive_carry, False)),
        Metric("deep_progression_share", "share", ratio_builder(is_deep_progression, is_deep_progression, False)),
        Metric("progressive_pass_completion", "rate", ratio_builder(is_progressive_pass, is_progressive_attempt, True)),
        Metric("progressive_receipt_share", "share", recipient_share),
        Metric("between_lines_receipt_rate", "rate", ratio_builder(flag("between"), flag("usable"), True), is_360=True),
        Metric("between_lines_receipt_share", "share", ratio_builder(flag("between"), flag("between"), False), is_360=True),
        Metric("receipt_nearest_opponent_yards", "rate", distance, proportion=False, is_360=True),
    ]


def coverage_table(matches: list[Match], receipts: dict[str, Receipt], players: pd.DataFrame) -> pd.DataFrame:
    def in_zone(event: dict) -> bool:
        return event["id"] in receipts

    def usable(event: dict) -> bool:
        return in_zone(event) and receipts[event["id"]].usable

    per_match = per_match_ratio(matches, usable, in_zone, True)
    pooled = pooled_shares(per_match).rename(
        columns={"numerator": "usable_frames", "denominator": "zone_receipts", "value": "coverage"}
    )
    return pooled.merge(players[["team", "player", "group", "minutes_regular"]], on=["team", "player"])


def coverage_flags(coverage: pd.DataFrame) -> pd.DataFrame:
    peers = coverage[(coverage["team"] != TEAM) & (coverage["minutes_regular"] >= MIN_MINUTES) & (coverage["zone_receipts"] > 0)]
    spread = peers.groupby("group")["coverage"].quantile([0.25, 0.5, 0.75]).unstack()
    spread.columns = ["peer_coverage_q1", "peer_coverage_median", "peer_coverage_q3"]
    merged = coverage.merge(spread, left_on="group", right_index=True, how="left")
    gap = (merged["coverage"] - merged["peer_coverage_median"]).abs()
    merged["context_only"] = gap > merged["peer_coverage_q3"] - merged["peer_coverage_q1"]
    return merged


def state_matches(matches: list[Match], state: str) -> list[Match]:
    filtered = []
    for match in matches:
        goals = goal_events(match.events)
        events = [e for e in match.events if state_of(goal_diff_before(goals, e["index"])) == state]
        filtered.append(replace(match, events=events))
    return filtered


def state_minutes_of(matches: list[Match], player: str) -> dict[str, float]:
    totals = dict.fromkeys(STATE_LABELS, 0.0)
    for match in matches:
        by_index = {e["index"]: e for e in match.events}
        goals = goal_events(match.events)
        for interval in match.intervals:
            if interval.team != TEAM or interval.player != player or interval.period not in REGULAR_PERIODS:
                continue
            cuts = [
                (g["index"], timestamp_seconds(by_index[g["index"]]))
                for g in goals
                if g["period"] == interval.period and interval.start_index < g["index"] <= interval.end_index
            ]
            points = [(interval.start_index, interval.start_seconds), *sorted(cuts), (interval.end_index, interval.end_seconds)]
            for (index, start), (_, end) in zip(points, points[1:]):
                state = state_of(goal_diff_before(goals, index + 1))
                totals[state] += (end - start) / 60
    return totals


def pooled_value(rows: pd.DataFrame) -> tuple[float, float, float]:
    numerator, denominator = rows["numerator"].sum(), rows["denominator"].sum()
    return numerator, denominator, numerator / denominator if denominator > 0 else np.nan


def side_of(value: float, median: float) -> str | None:
    if np.isnan(value):
        return None
    if np.isclose(value, median):
        return "equal"
    return "above" if value > median else "below"


def england_rows(per_match: pd.DataFrame, player: str) -> pd.DataFrame:
    return per_match[(per_match["team"] == TEAM) & (per_match["player"] == player)]


def robustness(
    matches: list[Match], evaluated: pd.DataFrame, metrics: list[Metric], per_match: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    standouts = evaluated[evaluated["standout_main"] | evaluated["standout_strict"]]
    stage_by_match = {m.match_id: "group" if m.stage == GROUP_STAGE else "knockout" for m in matches}
    by_state = {
        metric.name: {state: metric.build(state_matches(matches, state), REGULAR_PERIODS) for state in STATE_LABELS}
        for metric in metrics
        if metric.name in set(standouts["metric"])
    }
    rows = []
    for _, standout in standouts.iterrows():
        name, player, median = standout["metric"], standout["player"], standout["median"]
        own = england_rows(per_match[name], player)
        loo = {match_id: pooled_value(own[own["match_id"] != match_id]) for match_id in own["match_id"]}
        loo_values = [v for _, _, v in loo.values() if not np.isnan(v)]
        full_side = side_of(standout["value"], median)
        summary = {
            "metric": name,
            "player": player,
            "value": standout["value"],
            "peer_median": median,
            "loo_min": min(loo_values),
            "loo_max": max(loo_values),
            "loo_side_changes": any(side_of(v, median) != full_side for v in loo_values),
        }
        minutes = state_minutes_of(matches, player)
        splits = [("leave_one_match_out", str(match_id), values, np.nan) for match_id, values in loo.items()]
        for state, label in STATE_LABELS.items():
            values = pooled_value(england_rows(by_state[name][state], player))
            splits.append(("game_state", label, values, minutes[state]))
        stages = own["match_id"].map(stage_by_match)
        for stage in ("group", "knockout"):
            splits.append(("stage", stage, pooled_value(own[stages == stage]), np.nan))
        for split, level, (numerator, denominator, value), split_minutes in splits:
            rows.append(
                {
                    **summary,
                    "split": split,
                    "level": level,
                    "numerator": numerator,
                    "denominator": denominator,
                    "split_value": value,
                    "split_minutes": split_minutes,
                    "side_vs_peer_median": side_of(value, median),
                }
            )
    return pd.DataFrame(rows)


def progressive_pairs(matches: list[Match]) -> pd.DataFrame:
    counts: dict[tuple[str, str], int] = {}
    matches_with: dict[tuple[str, str], int] = {}
    shared: dict[tuple[str, str], int] = {}
    together: dict[tuple[str, str], int] = {}
    for match in matches:
        spells: dict[str, list] = {}
        for interval in match.intervals:
            if interval.team == TEAM and interval.period in REGULAR_PERIODS:
                spells.setdefault(interval.player, []).append(interval)
        passes = [
            e for e in match.events
            if e["period"] in REGULAR_PERIODS and e["team"]["name"] == TEAM and is_progressive_pass(e)
        ]
        for first, second in combinations(sorted(spells), 2):
            overlap = any(
                a.period == b.period and min(a.end_index, b.end_index) > max(a.start_index, b.start_index)
                for a in spells[first]
                for b in spells[second]
            )
            if not overlap:
                continue
            both = sum(
                any(a.covers(e) for a in spells[first]) and any(b.covers(e) for b in spells[second]) for e in passes
            )
            for pair in ((first, second), (second, first)):
                shared[pair] = shared.get(pair, 0) + 1
                together[pair] = together.get(pair, 0) + both
        seen: set[tuple[str, str]] = set()
        for event in passes:
            if "recipient" not in event["pass"]:
                continue
            pair = (event["player"]["name"], event["pass"]["recipient"]["name"])
            counts[pair] = counts.get(pair, 0) + 1
            seen.add(pair)
        for pair in seen:
            matches_with[pair] = matches_with.get(pair, 0) + 1
    rows = [
        {
            "passer": pair[0],
            "recipient": pair[1],
            "progressive_passes": count,
            "team_progressive_passes_both_on_pitch": together.get(pair, 0),
            "share": count / together[pair] if together.get(pair) else np.nan,
            "matches_with_pair": matches_with[pair],
            "matches_shared": shared.get(pair, 0),
        }
        for pair, count in counts.items()
    ]
    return pd.DataFrame(rows).sort_values(["progressive_passes", "share"], ascending=False).reset_index(drop=True)


def receipt_detail(
    matches: list[Match], receipts: dict[str, Receipt], coverage: pd.DataFrame, players: pd.DataFrame
) -> pd.DataFrame:
    def flag(test: Callable[[Receipt], bool]) -> Callable[[dict], bool]:
        return lambda e: e["id"] in receipts and test(receipts[e["id"]])

    def pooled(numerator: Callable[[Receipt], bool], denominator: Callable[[Receipt], bool], own: bool) -> pd.DataFrame:
        table = per_match_ratio(matches, flag(numerator), flag(denominator), own)
        return pooled_shares(table).set_index(["team", "player"])

    def visible(r: Receipt) -> bool:
        return r.usable and r.visible >= COVERAGE_MIN_SHARE

    any_frame = any_frame_counts(matches)
    tables = {
        "between_main": pooled(lambda r: r.between, lambda r: r.usable, True),
        "between_sens": pooled(lambda r: r.between_sens, lambda r: r.usable, True),
        "between_main_visible80": pooled(lambda r: r.between and visible(r), visible, True),
        "share_main": pooled(lambda r: r.between, lambda r: r.between, False),
        "share_sens": pooled(lambda r: r.between_sens, lambda r: r.between_sens, False),
    }
    result = coverage.set_index(["team", "player"])
    for name, table in tables.items():
        result[f"{name}_numerator"] = table["numerator"]
        result[f"{name}_denominator"] = table["denominator"]
        result[f"{name}_value"] = table["value"]
    result = result.join(any_frame)
    core = players[(players["team"] == TEAM) & (players["minutes_regular"].round() >= CORE_MINUTES)]
    result["england_core"] = result.index.isin(list(zip(core["team"], core["player"])))
    return result.reset_index()


def any_frame_counts(matches: list[Match]) -> pd.DataFrame:
    rows = []
    for match in matches:
        frames = load_frames(match.match_id)
        by_id = {e["id"]: e for e in match.events}
        for event in match.events:
            if event["period"] not in REGULAR_PERIODS or not is_zone_receipt(event, by_id):
                continue
            frame = frames.get(event["id"])
            if frame is None:
                continue
            origin = event["location"]
            ahead, behind = neighbours_ahead_behind(frame, (origin[0], origin[1]))
            rows.append(
                {
                    "team": event["team"]["name"],
                    "player": event["player"]["name"],
                    "any_frame_receipts": 1,
                    "any_frame_between": int(ahead >= BETWEEN_MAIN_MIN and behind >= BETWEEN_MAIN_MIN),
                }
            )
    return pd.DataFrame(rows).groupby(["team", "player"]).sum()


def extra_time_table(matches: list[Match], metrics: list[Metric]) -> pd.DataFrame:
    tables = [
        pooled_shares(metric.build(matches, EXTRA_TIME_PERIODS)).assign(metric=metric.name, periods="extra_time")
        for metric in metrics
    ]
    return pd.concat(tables, ignore_index=True)


def definitions_table() -> pd.DataFrame:
    wyscout_pass = "https://dataglossary.wyscout.com/progressive_pass/"
    wyscout_run = "https://dataglossary.wyscout.com/progressive_run/"
    player_glossary = (
        "https://support.hudl.com/s/article/event-data-glossary-player-metrics"
        "?language=en_US&topic=Statsbomb_Global_Football_Data_Glossary"
    )
    own_doc = "Our own rule, given in full in the definition column; src/central_circulation_360.py"
    restarts = "Pass types Throw-in, Free Kick, Corner, Goal Kick, Kick Off; extra time"
    attempts = restarts + "; outcomes Unknown and Injury Clearance"
    receipt_exclusions = (
        "Incomplete receipts; receipts from restart passes; x<50 or x>=102; no frame or invalid perspective; extra time"
    )
    rows = [
        ("progressive_pass_share", "share", "Player's completed progressive open-play passes / team's while on pitch. Progressive: 30/15/10 m closer to goal (own half / across halves / opponent half).", "Wyscout (distances); share is own", wyscout_pass, attempts),
        ("progressive_carry_share", "share", "Player's progressive carries / team's while on pitch; same distances applied to StatsBomb derived carries.", "Wyscout (distances); share is own", wyscout_run, "Extra time"),
        ("deep_progression_share", "share", "Player's completed open-play passes and carries with start x<80 and end x>=80 / team's while on pitch. Dribbles enter through the carry that follows them (no end location on Dribble events).", "StatsBomb; share is own", player_glossary, restarts),
        ("progressive_pass_completion", "rate", "Completed / attempted progressive open-play passes (minimum 15 attempts). Incomplete passes are located where they were cut out, so attempts stopped early are not counted as progressive.", "Wyscout (distances); rate on StatsBomb outcome", wyscout_pass, attempts),
        ("progressive_receipt_share", "share", "Completed progressive open-play passes with the player as pass recipient / team's completed progressive passes while on pitch.", "own", "src/players_connections.py", attempts),
        ("between_lines_receipt_rate", "rate", "Completed receipts, 50<=x<102, with 2+ visible outfield opponents ahead and 2+ behind within 20 yd / such receipts with a valid frame (minimum 15).", "own", own_doc, receipt_exclusions),
        ("between_lines_receipt_share", "share", "Player's between-lines receipts / team's between-lines receipts while on pitch.", "own", own_doc, receipt_exclusions),
        ("receipt_nearest_opponent_yards", "rate", "Mean distance in yards to the nearest visible opponent (goalkeeper included) at receipts 50<=x<102 (minimum 15).", "own", "src/players_connections.py", receipt_exclusions + "; frames with no visible opponent"),
        ("progressive_pairs", "context", "Completed progressive open-play passes by passer and recipient / team's completed progressive passes while both are on pitch; matches with the pair / matches shared.", "own", "src/players_connections.py", attempts),
    ]
    return pd.DataFrame(rows, columns=["metric", "kind", "definition", "source", "url_or_doc", "exclusions"])


def chance_tables(evaluated: pd.DataFrame, peers: pd.DataFrame) -> pd.DataFrame:
    tables = [chance_check(evaluated, peers).assign(metric="all")]
    for name, subset in evaluated.groupby("metric", sort=False):
        tables.append(chance_check(subset, peers[peers["metric"] == name]).assign(metric=name))
    return pd.concat(tables, ignore_index=True)


def run() -> None:
    matches = load_matches()
    players = player_minutes(matches)
    receipts = receipt_index(matches)
    metrics = metrics_of(receipts)
    coverage = coverage_flags(coverage_table(matches, receipts, players))
    england_coverage = coverage[coverage["team"] == TEAM].set_index("player")

    per_match, evaluated, distributions, standouts = {}, [], [], []
    for metric in metrics:
        table = metric.build(matches, REGULAR_PERIODS)
        per_match[metric.name] = table
        judged = evaluate_metric(table, players, BLOCK, metric.name, metric.kind, proportion=metric.proportion)
        for column in ("coverage", "peer_coverage_q1", "peer_coverage_median", "peer_coverage_q3", "context_only"):
            judged[column] = judged["player"].map(england_coverage[column]) if metric.is_360 else None
        evaluated.append(judged)
        distributions.append(peer_distribution(table, players, metric.kind).assign(metric=metric.name))
        standouts.append(peer_standouts(table, players, BLOCK, metric.name, metric.kind))
    evaluated_table = pd.concat(evaluated, ignore_index=True)
    peers = pd.concat(standouts, ignore_index=True)

    outputs = {
        "evaluated": evaluated_table,
        "per_match": pd.concat([t.assign(metric=name) for name, t in per_match.items()], ignore_index=True),
        "peers": pd.concat(distributions, ignore_index=True),
        "peer_standouts": peers,
        "chance_check": chance_tables(evaluated_table, peers),
        "robustness": robustness(matches, evaluated_table, metrics, per_match),
        "360": receipt_detail(matches, receipts, coverage, players),
        "pairs": progressive_pairs(matches),
        "extra_time": extra_time_table(matches, metrics),
        "definitions": definitions_table(),
    }
    for name, table in outputs.items():
        table.to_csv(output_file(name), index=False)


if __name__ == "__main__":
    run()
