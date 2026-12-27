import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from build_up import OWN_THIRD_X, PROCESSED_DIR, load_frames
from central_circulation_360 import visible_share
from england_positions import TEAM
from final_third_attack_360 import frame_has_valid_perspective, is_open_play_pass
from match_timeline import goal_diff_before, goal_events, state_of
from players_common import (
    EXTRA_TIME_PERIODS,
    GROUP_STAGE,
    MIN_ATTEMPTS,
    MIN_MINUTES,
    REGULAR_PERIODS,
    EventFlag,
    EventWeight,
    Match,
    chance_check,
    evaluate_metric,
    load_matches,
    metric_table,
    peer_distribution,
    peer_standouts,
    per_match_ratio,
    player_minutes,
    pooled_shares,
    reference_pool,
)
from possession_style import FORWARD_ANGLE

BLOCK = "pressure_target"
PREFIX = f"players_{BLOCK}"
OWN_HALF_X = 60.0
NEAR_RADIUS = 5.0
GOAL_KICK = "Goal Kick"
UNCLEAR_OUTCOMES = ("Unknown", "Injury Clearance")
INJURY_CLEARANCE = "Injury Clearance"
ON_BALL_TYPES = ("Pass", "Carry", "Shot", "Dribble", "Ball Receipt*", "Ball Recovery", "Clearance")
GAME_STATES = ("winning", "drawing", "losing")
STAGE_SPLITS = ("group", "knockout")
OPEN_PLAY_NOTE = "Excludes pass types Throw-in, Free Kick, Corner, Goal Kick, Kick Off; no play pattern excluded; periods 1-2"


@dataclass(frozen=True)
class Metric:
    name: str
    kind: str
    numerator: EventFlag
    denominator: EventFlag
    own_denominator: bool
    weight: EventWeight | None = None
    proportion: bool = True
    uses_360: bool = False


def type_of(event: dict) -> str:
    return event["type"]["name"]


def outcome_of(event: dict) -> str | None:
    return event.get("pass", {}).get("outcome", {}).get("name")


def pass_type_of(event: dict) -> str | None:
    return event.get("pass", {}).get("type", {}).get("name")


def is_open_pass(event: dict) -> bool:
    return type_of(event) == "Pass" and is_open_play_pass(event)


def in_own_third(event: dict) -> bool:
    return event["location"][0] < OWN_THIRD_X


def is_own_third_pass(event: dict) -> bool:
    return is_open_pass(event) and in_own_third(event)


def is_own_third_pass_with_goal_kicks(event: dict) -> bool:
    return is_own_third_pass(event) or (type_of(event) == "Pass" and pass_type_of(event) == GOAL_KICK and in_own_third(event))


def is_own_third_receipt(event: dict) -> bool:
    return (
        type_of(event) == "Ball Receipt*"
        and "outcome" not in event.get("ball_receipt", {})
        and event["open_play_receipt"]
        and in_own_third(event)
    )


def is_pressed_pass(event: dict) -> bool:
    return is_open_pass(event) and bool(event.get("under_pressure"))


def is_free_pass(event: dict) -> bool:
    return is_open_pass(event) and not event.get("under_pressure")


def completed(flag: EventFlag) -> EventFlag:
    return lambda event: flag(event) and outcome_of(event) is None


def is_failed_dribble(event: dict) -> bool:
    return type_of(event) == "Dribble" and event["dribble"]["outcome"]["name"] == "Incomplete"


def is_loss(event: dict) -> bool:
    if type_of(event) in ("Miscontrol", "Dispossessed") or is_failed_dribble(event):
        return True
    return is_open_pass(event) and outcome_of(event) not in (None, INJURY_CLEARANCE)


def is_ball_action(event: dict) -> bool:
    if type_of(event) in ("Miscontrol", "Dispossessed", "Dribble"):
        return True
    return is_open_pass(event) and outcome_of(event) != INJURY_CLEARANCE


def is_counted_loss(event: dict) -> bool:
    return is_loss(event) and not event["duplicate_loss"]


def in_own_half(flag: EventFlag) -> EventFlag:
    return lambda event: flag(event) and event["location"][0] < OWN_HALF_X


def has_usable_frame(event: dict) -> bool:
    return is_own_third_pass(event) and event["frame_usable"]


def has_opponent_distance(event: dict) -> bool:
    return has_usable_frame(event) and event["nearest_opponent"] is not None


METRICS = (
    Metric("own_third_pass_share", "share", is_own_third_pass, is_own_third_pass, False),
    Metric("own_third_pass_share_with_goal_kicks", "share", is_own_third_pass_with_goal_kicks, is_own_third_pass_with_goal_kicks, False),
    Metric("own_third_receipt_share", "share", is_own_third_receipt, is_own_third_receipt, False),
    Metric("pressured_pass_share", "rate", is_pressed_pass, is_open_pass, True),
    Metric("pressured_pass_completion", "rate", completed(is_pressed_pass), is_pressed_pass, True),
    Metric("unpressured_pass_completion", "rate", completed(is_free_pass), is_free_pass, True),
    Metric("loss_rate", "rate", is_counted_loss, is_ball_action, True),
    Metric("loss_rate_own_half", "rate", in_own_half(is_counted_loss), in_own_half(is_ball_action), True),
    Metric(
        "own_third_nearest_opponent_distance",
        "rate",
        has_opponent_distance,
        has_opponent_distance,
        True,
        lambda event: event["nearest_opponent"],
        False,
        True,
    ),
    Metric(
        "own_third_opponents_within_5y",
        "rate",
        has_usable_frame,
        has_usable_frame,
        True,
        lambda event: event["opponents_near"],
        False,
        True,
    ),
)

COVERAGE = Metric("frame_coverage", "rate", has_usable_frame, is_own_third_pass, True)


def circle_points(centre: list[float]) -> np.ndarray:
    return np.array(
        [
            (centre[0] + radius * math.cos(angle), centre[1] + radius * math.sin(angle))
            for radius in (NEAR_RADIUS / 2, NEAR_RADIUS)
            for angle in np.linspace(0.0, 2 * math.pi, 16, endpoint=False)
        ]
    )


def add_frame_measures(event: dict, frame: dict | None) -> None:
    event["frame_usable"] = frame is not None and frame_has_valid_perspective(event, frame)
    if not event["frame_usable"]:
        return
    distances = [math.dist(event["location"][:2], p["location"][:2]) for p in frame["freeze_frame"] if not p["teammate"]]
    event["nearest_opponent"] = min(distances) if distances else None
    event["opponents_near"] = sum(d <= NEAR_RADIUS for d in distances)
    event["circle_visible_share"] = visible_share(frame, circle_points(event["location"]))


def mark_duplicate_losses(events: list[dict]) -> None:
    open_loss: dict[str, tuple[str, int, int]] = {}
    for event in sorted(events, key=lambda e: e["index"]):
        team = event["team"]["name"]
        player = event.get("player", {}).get("name")
        event["duplicate_loss"] = False
        if player is None:
            continue
        if is_loss(event):
            key = (player, event["period"], event["possession"])
            event["duplicate_loss"] = open_loss.get(team) == key
            open_loss[team] = key
        elif team in open_loss and type_of(event) in ON_BALL_TYPES:
            other_player = player != open_loss[team][0]
            completed_pass = type_of(event) == "Pass" and outcome_of(event) is None
            failed_receipt = "outcome" in event.get("ball_receipt", {})
            if (other_player and not failed_receipt) or completed_pass:
                del open_loss[team]


def annotate(match: Match) -> None:
    frames = load_frames(match.match_id)
    goals = goal_events(match.events, TEAM)
    passes = {e["id"]: e for e in match.events if type_of(e) == "Pass"}
    mark_duplicate_losses(match.events)
    for event in match.events:
        event["game_state"] = state_of(goal_diff_before(goals, event["index"]))
        if type_of(event) == "Ball Receipt*":
            related = [passes[i] for i in event.get("related_events", []) if i in passes]
            event["open_play_receipt"] = all(is_open_play_pass(p) for p in related)
        if is_own_third_pass(event):
            add_frame_measures(event, frames.get(event["id"]))


def ratio(matches: list[Match], metric: Metric, periods: tuple[int, ...] = REGULAR_PERIODS) -> pd.DataFrame:
    return per_match_ratio(matches, metric.numerator, metric.denominator, metric.own_denominator, metric.weight, periods)


def coverage_table(matches: list[Match], players: pd.DataFrame) -> pd.DataFrame:
    table = metric_table(ratio(matches, COVERAGE), players)
    groups = table.loc[table["team"] == TEAM, "group"].dropna().unique()
    stats = {}
    for group in groups:
        pool = reference_pool(table, "rate", group, MIN_MINUTES, MIN_ATTEMPTS)["value"]
        stats[group] = {
            "peer_n": len(pool),
            "peer_median": pool.median(),
            "peer_q1": pool.quantile(0.25),
            "peer_q3": pool.quantile(0.75),
        }
    england = table[(table["team"] == TEAM) & table["group"].notna()].copy()
    england = england.join(pd.DataFrame([stats[g] for g in england["group"]], index=england.index))
    gap = (england["value"] - england["peer_median"]).abs()
    england["context_only"] = gap > (england["peer_q3"] - england["peer_q1"])
    circle = pd.DataFrame(
        {"player": e["player"]["name"], "circle_visible_share": e["circle_visible_share"]}
        for match in matches
        for e in match.events
        if e["period"] in REGULAR_PERIODS and e["team"]["name"] == TEAM and has_usable_frame(e)
    )
    england = england.merge(circle.groupby("player", as_index=False).mean(), on="player", how="left")
    return england.rename(columns={"numerator": "frames_usable", "denominator": "events", "value": "coverage"})


def state_minutes(matches: list[Match], player: str) -> dict[str, float]:
    minutes = dict.fromkeys((*GAME_STATES, *STAGE_SPLITS), 0.0)
    for match in matches:
        goals = goal_events(match.events, TEAM)
        by_index = {e["index"]: e for e in match.events}
        stage = "group" if match.stage == GROUP_STAGE else "knockout"
        for spell in match.intervals:
            if spell.team != TEAM or spell.player != player or spell.period not in REGULAR_PERIODS:
                continue
            cuts = [(g["index"], by_index[g["index"]]) for g in goals if g["period"] == spell.period]
            start, start_index = spell.start_seconds, spell.start_index
            for index, goal in sorted(cuts, key=lambda c: c[0]):
                if not spell.start_index <= index <= spell.end_index:
                    continue
                seconds = sum(float(part) * scale for part, scale in zip(goal["timestamp"].split(":"), (3600, 60, 1)))
                minutes[state_of(goal_diff_before(goals, index))] += (seconds - start) / 60
                start, start_index = seconds, index + 1
            minutes[state_of(goal_diff_before(goals, start_index))] += (spell.end_seconds - start) / 60
            minutes[stage] += spell.minutes
    return minutes


def pooled_value(rows: pd.DataFrame) -> tuple[float, float, float]:
    numerator, denominator = float(rows["numerator"].sum()), float(rows["denominator"].sum())
    return numerator, denominator, numerator / denominator if denominator else np.nan


def filtered(metric: Metric, state: str) -> Metric:
    return Metric(
        metric.name,
        metric.kind,
        lambda event: event["game_state"] == state and metric.numerator(event),
        lambda event: event["game_state"] == state and metric.denominator(event),
        metric.own_denominator,
        metric.weight,
        metric.proportion,
    )


def robustness_rows(matches: list[Match], metric: Metric, per_match: pd.DataFrame, standout: pd.Series) -> list[dict]:
    player, median = standout["player"], standout["median"]

    def of_player(table: pd.DataFrame) -> pd.DataFrame:
        return table[(table["team"] == TEAM) & (table["player"] == player)]

    base = {"block": BLOCK, "metric": metric.name, "player": player, "value": standout["value"], "peer_median": median}
    own = of_player(per_match)
    side = np.sign(standout["value"] - median)
    loo = [pooled_value(own[own["match_id"] != m])[2] for m in own.loc[own["denominator"] > 0, "match_id"]]
    rows = [
        {
            **base,
            "split": "leave_one_match_out",
            "level": "all",
            "min": min(loo),
            "max": max(loo),
            "side_changes": any(np.sign(v - median) != side for v in loo),
        }
    ]
    minutes = state_minutes(matches, player)
    splits = [("game_state", state, of_player(ratio(matches, filtered(metric, state)))) for state in GAME_STATES]
    for stage in STAGE_SPLITS:
        ids = [m.match_id for m in matches if (m.stage == GROUP_STAGE) == (stage == "group")]
        splits.append(("stage", stage, own[own["match_id"].isin(ids)]))
    for split, level, table in splits:
        numerator, denominator, value = pooled_value(table)
        rows.append(
            {
                **base,
                "split": split,
                "level": level,
                "numerator": numerator,
                "denominator": denominator,
                "split_value": value,
                "minutes": minutes[level],
                "side_changes": bool(np.sign(value - median) != side) if denominator else None,
            }
        )
    return rows


def pressure_drop(matches: list[Match], players: pd.DataFrame) -> pd.DataFrame:
    pressed = Metric("pressed", "rate", completed(is_pressed_pass), is_pressed_pass, True)
    free = Metric("free", "rate", completed(is_free_pass), is_free_pass, True)
    every = Metric("all", "rate", completed(is_open_pass), is_open_pass, True)
    clear = lambda event: is_pressed_pass(event) and outcome_of(event) not in UNCLEAR_OUTCOMES
    clean = Metric("clean", "rate", completed(clear), clear, True)
    keys = ["team", "player"]
    table = metric_table(ratio(matches, pressed), players)
    for metric in (free, every, clean):
        other = pooled_shares(ratio(matches, metric))[keys + ["denominator", "value"]]
        table = table.merge(other.rename(columns={"denominator": f"n_{metric.name}", "value": metric.name}), on=keys)
    table["drop_vs_unpressured"] = table["value"] - table["free"]
    table["sb_change_vs_all"] = table["value"] - table["all"]
    table = table.rename(columns={"value": "pressed", "denominator": "n_pressed", "numerator": "completed_pressed"})
    pool = table[(table["team"] != TEAM) & (table["minutes_regular"] >= MIN_MINUTES) & (table["n_pressed"] >= MIN_ATTEMPTS)]
    england = table[(table["team"] == TEAM) & table["group"].notna()].copy()
    for column in ("drop_vs_unpressured", "sb_change_vs_all"):
        peers = [pool.loc[pool["group"] == g, column].dropna() for g in england["group"]]
        england[f"{column}_peer_n"] = [len(p) for p in peers]
        england[f"{column}_peer_mean"] = [p.mean() for p in peers]
        england[f"{column}_peer_median"] = [p.median() for p in peers]
        england[f"{column}_rank"] = [int((p > v).sum()) + 1 for p, v in zip(peers, england[column])]
    england["enough_attempts"] = england["n_pressed"] >= MIN_ATTEMPTS
    return england


def is_forward_pass(event: dict) -> bool:
    return is_open_pass(event) and abs(event["pass"]["angle"]) <= FORWARD_ANGLE


def forward_passes(matches: list[Match], players: pd.DataFrame) -> pd.DataFrame:
    keys = ["team", "player"]
    table = players[keys + ["group", "minutes_regular"]]
    for suffix, pressure in (("pressed", is_pressed_pass), ("unpressed", is_free_pass)):
        flag = lambda event, pressure=pressure: is_forward_pass(event) and pressure(event)
        pooled = pooled_shares(per_match_ratio(matches, completed(flag), flag, True))
        counts = pooled[keys + ["numerator", "denominator"]].rename(
            columns={"numerator": f"completed_{suffix}", "denominator": f"attempted_{suffix}"}
        )
        table = table.merge(counts, on=keys, how="left")
    columns = [c for c in table.columns if c.startswith(("completed_", "attempted_"))]
    table[columns] = table[columns].fillna(0).astype(int)
    return table[table["attempted_pressed"] + table["attempted_unpressed"] > 0]


def definitions() -> pd.DataFrame:
    glossary = "https://support.hudl.com/s/article/event-data-glossary-player-metrics?language=en_US&topic=Statsbomb_Global_Football_Data_Glossary"
    spec = "StatsBomb Open Data Events v4.0.0, https://github.com/hudl/open-data/tree/master/doc"
    own_rule = "Our own rule, given in full in the definition and exclusions columns; src/players_pressure_target.py"
    rows = [
        ("own_third_pass_share", "share", "Player open-play passes starting at x<40 / team open-play passes starting at x<40 while on pitch", "own", own_rule, OPEN_PLAY_NOTE),
        ("own_third_pass_share_with_goal_kicks", "share", "As own_third_pass_share plus goal-kick passes in numerator and denominator", "own", own_rule, "Excludes Throw-in, Free Kick, Corner, Kick Off"),
        ("own_third_receipt_share", "share", "Player complete ball receipts at x<40 / team complete ball receipts at x<40 while on pitch", "own", own_rule, "Excludes receipts of Throw-in, Free Kick, Corner, Goal Kick, Kick Off passes"),
        ("pressured_pass_share", "rate", "Own open-play passes with under_pressure / own open-play passes", "own (flag: StatsBomb under_pressure)", spec, OPEN_PLAY_NOTE),
        ("pressured_pass_completion", "rate", "Pressured Pass%: proportion of pressured passes that were completed (no pass.outcome)", "StatsBomb", glossary, f"{OPEN_PLAY_NOTE}. Out, Incomplete, Pass Offside, Unknown and Injury Clearance stay in the denominator as not completed"),
        ("unpressured_pass_completion", "rate", "Completed / attempted open-play passes without under_pressure", "own", own_rule, f"{OPEN_PLAY_NOTE}. Same outcome treatment"),
        ("loss_rate", "rate", "(miscontrol + incomplete dribble + dispossessed + open-play passes with outcome Incomplete, Out, Pass Offside or Unknown) / (open-play passes + dribbles + miscontrols + dispossessed)", "own (StatsBomb Turnovers covers only miscontrol + failed dribble)", own_rule, "Set-piece passes and Injury Clearance passes excluded. Repeated losses by the same player in the same possession with no teammate on-ball action or completed pass in between count once in the numerator; denominator keeps every action"),
        ("loss_rate_own_half", "rate", "loss_rate restricted to events starting at x<60", "own", own_rule, "As loss_rate"),
        ("own_third_nearest_opponent_distance", "rate", "Mean distance (yards) from actor to nearest visible opponent at own open-play passes starting at x<40", "own (360)", own_rule, "Frames failing frame_has_valid_perspective or with no visible opponent excluded; opposing keeper included"),
        ("own_third_opponents_within_5y", "rate", "Mean number of visible opponents within 5 yards of the actor at own open-play passes starting at x<40", "own (360)", own_rule, "Frames failing frame_has_valid_perspective excluded; opposing keeper included; not the same as under_pressure"),
    ]
    return pd.DataFrame(rows, columns=["metric", "kind", "definition", "source", "url_or_doc", "exclusions"])


def build() -> dict[str, pd.DataFrame]:
    matches = load_matches()
    players = player_minutes(matches)
    for match in matches:
        annotate(match)
    coverage = coverage_table(matches, players)
    context = dict(zip(coverage["player"], coverage["context_only"]))
    evaluated, per_match_tables, peers, standouts, checks, robustness, extra = [], [], [], [], [], [], []
    for metric in METRICS:
        per_match = ratio(matches, metric)
        result = evaluate_metric(per_match, players, BLOCK, metric.name, metric.kind, metric.proportion)
        result["context_only"] = [metric.uses_360 and bool(context.get(p, False)) for p in result["player"]]
        others = peer_standouts(per_match, players, BLOCK, metric.name, metric.kind)
        evaluated.append(result)
        standouts.append(others)
        checks.append(chance_check(result, others).assign(metric=metric.name))
        per_match_tables.append(per_match[per_match["denominator"] > 0].assign(metric=metric.name))
        peers.append(peer_distribution(per_match, players, metric.kind).assign(metric=metric.name))
        for _, row in result[result["standout_main"] | result["standout_strict"]].iterrows():
            robustness += robustness_rows(matches, metric, per_match, row)
        overtime = pooled_shares(ratio(matches, metric, EXTRA_TIME_PERIODS))
        extra.append(overtime[(overtime["team"] == TEAM) & (overtime["denominator"] > 0)].assign(metric=metric.name))
    all_evaluated = pd.concat(evaluated, ignore_index=True)
    all_standouts = pd.concat(standouts, ignore_index=True)
    checks.append(chance_check(all_evaluated, all_standouts).assign(metric="all"))
    return {
        "evaluated": all_evaluated,
        "per_match": pd.concat(per_match_tables, ignore_index=True),
        "peers": pd.concat(peers, ignore_index=True),
        "peer_standouts": all_standouts,
        "chance_check": pd.concat(checks, ignore_index=True),
        "robustness": pd.DataFrame(robustness),
        "extra_time": pd.concat(extra, ignore_index=True),
        "360": coverage,
        "pressure_drop": pressure_drop(matches, players),
        "definitions": definitions(),
        "forward": forward_passes(matches, players),
    }


def main() -> None:
    for name, table in build().items():
        table.to_csv(PROCESSED_DIR / f"{PREFIX}_{name}.csv", index=False)


if __name__ == "__main__":
    main()
