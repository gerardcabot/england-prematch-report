import math
from pathlib import Path

import numpy as np
import pandas as pd

from build_up import BOX_X, BOX_Y, FINAL_THIRD_X, PROCESSED_DIR, load_frames, timestamp_seconds
from england_positions import TEAM
from final_third_attack import PENALTY, SET_PIECE_PATTERNS, in_box, pass_type_name
from final_third_attack_360 import KEEPER_POSITION, frame_has_valid_perspective, triangle_contains
from match_timeline import goal_diff_before, goal_events, state_of
from players_common import (
    EXTRA_TIME_PERIODS,
    MIN_ATTEMPTS,
    MIN_MINUTES,
    REGULAR_PERIODS,
    EventFlag,
    EventWeight,
    Match,
    chance_check,
    evaluate_metric,
    load_matches,
    peer_distribution,
    peer_standouts,
    per_match_ratio,
    player_minutes,
)
from possession_style import RESTART_PASS_TYPES

BLOCK = "threat"
OPEN_SHOT_TYPE = "Open Play"
OFFSIDE = "Pass Offside"
WON_TACKLES = frozenset({"Won", "Success", "Success In Play", "Success Out"})
RECEIPT_METRIC = "receipt_space_final_third"
SHOT_DEFENDERS_METRIC = "shot_defenders_in_triangle"
CONTEXT_METRICS = (RECEIPT_METRIC, SHOT_DEFENDERS_METRIC)
STATES = ("winning", "drawing", "losing")
STAGE_LEVELS = ("group", "knockout")

MetricSpec = tuple[str, str, bool, EventFlag, EventFlag, bool, EventWeight | None]
Measures = dict[str, dict[str, float | None]]


def output(name: str) -> Path:
    return PROCESSED_DIR / f"players_{BLOCK}_{name}.csv"


def is_kind(event: dict, kind: str) -> bool:
    return event["type"]["name"] == kind


def set_piece_possession(event: dict) -> bool:
    return event["play_pattern"]["name"] in SET_PIECE_PATTERNS


def is_restart_pass(event: dict) -> bool:
    return is_kind(event, "Pass") and pass_type_name(event["pass"]) in RESTART_PASS_TYPES


def is_shot(event: dict) -> bool:
    return is_kind(event, "Shot") and event["shot"]["type"]["name"] != PENALTY


def is_penalty_shot(event: dict) -> bool:
    return is_kind(event, "Shot") and event["shot"]["type"]["name"] == PENALTY


def creates_shot(event: dict) -> bool:
    return is_kind(event, "Pass") and bool(event["pass"].get("shot_assist") or event["pass"].get("goal_assist"))


def shot_xg(event: dict) -> float:
    return event["shot"]["statsbomb_xg"]


class Lookups:
    def __init__(self, matches: list[Match]) -> None:
        events = [e for m in matches for e in m.events]
        self.delivery_receipts = {r for e in events if is_restart_pass(e) for r in e.get("related_events", ())}
        self.open_shot_xg = {
            e["shot"]["key_pass_id"]: shot_xg(e) for e in events if self.open_shot(e) and "key_pass_id" in e["shot"]
        }

    def open_action(self, event: dict) -> bool:
        if set_piece_possession(event) or is_restart_pass(event):
            return False
        return not (is_kind(event, "Ball Receipt*") and event["id"] in self.delivery_receipts)

    def open_shot(self, event: dict) -> bool:
        return is_shot(event) and event["shot"]["type"]["name"] == OPEN_SHOT_TYPE and not set_piece_possession(event)

    def set_piece_shot(self, event: dict) -> bool:
        return is_shot(event) and not self.open_shot(event)

    def open_key_pass(self, event: dict) -> bool:
        return creates_shot(event) and self.open_action(event) and event["id"] in self.open_shot_xg

    def set_piece_key_pass(self, event: dict) -> bool:
        return creates_shot(event) and not self.open_key_pass(event)

    def assisted_xg(self, event: dict) -> float:
        return self.open_shot_xg[event["id"]]

    def shot_involvement(self, event: dict) -> bool:
        return self.open_shot(event) or self.open_key_pass(event)

    def is_touch(self, event: dict) -> bool:
        kind = event["type"]["name"]
        if kind == "Pass":
            return event["pass"].get("outcome", {}).get("name") in (None, OFFSIDE)
        if kind == "Dribble":
            return event["dribble"]["outcome"]["name"] == "Complete"
        if kind == "Duel":
            duel = event["duel"]
            return duel["type"]["name"] == "Tackle" and duel.get("outcome", {}).get("name") in WON_TACKLES
        if kind == "Ball Receipt*":
            return "ball_receipt" not in event
        if kind == "Shot":
            return self.open_shot(event)
        return kind in ("Interception", "Clearance", "Block", "Goal Keeper")

    def box_touch(self, event: dict) -> bool:
        if "location" not in event or not self.open_action(event) or not self.is_touch(event):
            return False
        x, y = event["location"][:2]
        return x >= BOX_X and BOX_Y[0] <= y <= BOX_Y[1]

    def box_entry(self, event: dict) -> bool:
        if not self.open_action(event):
            return False
        if is_kind(event, "Pass") and "outcome" not in event["pass"]:
            end = event["pass"]["end_location"]
        elif is_kind(event, "Carry"):
            end = event["carry"]["end_location"]
        else:
            return False
        return not in_box(event["location"]) and in_box(end)

    def dribble(self, event: dict) -> bool:
        return is_kind(event, "Dribble") and self.open_action(event)

    def dribble_won(self, event: dict) -> bool:
        return self.dribble(event) and event["dribble"]["outcome"]["name"] == "Complete"

    def open_receipt(self, event: dict) -> bool:
        return (
            is_kind(event, "Ball Receipt*")
            and "ball_receipt" not in event
            and self.open_action(event)
            and event["location"][0] >= FINAL_THIRD_X
        )


def metric_specs(look: Lookups) -> list[MetricSpec]:
    return [
        ("shot_share", "share", True, look.open_shot, look.open_shot, False, None),
        ("np_xg_share", "share", True, look.open_shot, look.open_shot, False, shot_xg),
        ("np_xg_per_shot", "rate", False, look.open_shot, look.open_shot, True, shot_xg),
        ("key_pass_share", "share", True, look.open_key_pass, look.open_key_pass, False, None),
        ("xg_assisted_share", "share", True, look.open_key_pass, look.open_key_pass, False, look.assisted_xg),
        ("box_touch_share", "share", True, look.box_touch, look.box_touch, False, None),
        ("box_entry_share", "share", True, look.box_entry, look.box_entry, False, None),
        ("dribble_success", "rate", True, look.dribble_won, look.dribble, True, None),
        ("dribble_share", "share", True, look.dribble, look.dribble, False, None),
        ("shot_involvement_share", "share", True, look.shot_involvement, look.open_shot, False, None),
    ]


def receipt_space(event: dict, frame: dict) -> float | None:
    opponents = [p["location"] for p in frame["freeze_frame"] if not p["teammate"]]
    if not opponents:
        return None
    return min(math.dist(p[:2], event["location"][:2]) for p in opponents)


def defenders_in_triangle(event: dict) -> int | None:
    frame = event["shot"].get("freeze_frame")
    if frame is None:
        return None
    apex = tuple(event["location"][:2])
    return sum(
        triangle_contains(tuple(p["location"][:2]), apex)
        for p in frame
        if not p["teammate"] and p["position"]["name"] != KEEPER_POSITION
    )


def measure_values(matches: list[Match], look: Lookups) -> Measures:
    values: Measures = {metric: {} for metric in CONTEXT_METRICS}
    for match in matches:
        frames = load_frames(match.match_id)
        for event in match.events:
            if look.open_shot(event):
                values[SHOT_DEFENDERS_METRIC][event["id"]] = defenders_in_triangle(event)
            if look.open_receipt(event):
                frame = frames.get(event["id"])
                usable = frame is not None and frame_has_valid_perspective(event, frame)
                values[RECEIPT_METRIC][event["id"]] = receipt_space(event, frame) if usable else None
    return values


def measure_spec(metric: str, lookup: dict[str, float | None]) -> MetricSpec:
    def usable(event: dict) -> bool:
        return lookup.get(event["id"]) is not None

    def value(event: dict) -> float:
        return lookup[event["id"]]

    return (metric, "rate", False, usable, usable, True, value)


def build_per_match(matches: list[Match], spec: MetricSpec, periods: tuple[int, ...] = REGULAR_PERIODS) -> pd.DataFrame:
    numerator, denominator, own, weight = spec[3:]
    return per_match_ratio(matches, numerator, denominator, own, weight, periods)


def coverage_table(matches: list[Match], values: Measures, players: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric, lookup in values.items():
        counts: dict[tuple[str, str], list[int]] = {}
        for match in matches:
            for event in match.events:
                if event["id"] in lookup and event["period"] in REGULAR_PERIODS:
                    cell = counts.setdefault((event["team"]["name"], event["player"]["name"]), [0, 0])
                    cell[0] += lookup[event["id"]] is not None
                    cell[1] += 1
        rows.extend(
            {"metric": metric, "team": team, "player": player, "usable": usable, "events": events}
            for (team, player), (usable, events) in counts.items()
        )
    coverage = pd.DataFrame(rows)
    coverage["coverage"] = coverage["usable"] / coverage["events"]
    return add_peer_coverage(coverage.merge(players[["team", "player", "group", "minutes_regular"]], on=["team", "player"]))


def add_peer_coverage(coverage: pd.DataFrame) -> pd.DataFrame:
    pool = coverage[
        (coverage["team"] != TEAM) & (coverage["minutes_regular"] >= MIN_MINUTES) & (coverage["usable"] >= MIN_ATTEMPTS)
    ]
    stats = pool.groupby(["metric", "group"])["coverage"].quantile([0.25, 0.5, 0.75]).unstack()
    stats.columns = ["peer_q1", "peer_median", "peer_q3"]
    coverage = coverage.join(stats, on=["metric", "group"])
    gap = (coverage["coverage"] - coverage["peer_median"]).abs()
    coverage["context_only"] = gap > (coverage["peer_q3"] - coverage["peer_q1"])
    return coverage


def goal_times(match: Match, team: str) -> list[tuple[int, float, int]]:
    by_index = {e["index"]: e for e in match.events}
    return [
        (g["period"], timestamp_seconds(by_index[g["index"]]), 1 if g["owner"] == "england" else -1)
        for g in goal_events(match.events, team)
    ]


def state_minutes_of(matches: list[Match], team: str, player: str) -> dict[tuple[int, str], float]:
    minutes: dict[tuple[int, str], float] = {}
    for match in matches:
        goals = goal_times(match, team)
        for spell in match.intervals:
            if (spell.team, spell.player) != (team, player) or spell.period not in REGULAR_PERIODS:
                continue
            cuts = sorted(t for p, t, _ in goals if p == spell.period and spell.start_seconds < t < spell.end_seconds)
            edges = [spell.start_seconds, *cuts, spell.end_seconds]
            for start, end in zip(edges, edges[1:]):
                diff = sum(s for p, t, s in goals if (p, t) <= (spell.period, start))
                key = (match.match_id, state_of(diff))
                minutes[key] = minutes.get(key, 0.0) + (end - start) / 60
    return minutes


def state_matches(matches: list[Match], state: str) -> list[Match]:
    kept = []
    for match in matches:
        goals = {team: goal_events(match.events, team) for team in {t for t, _ in match.starters}}
        events = [e for e in match.events if state_of(goal_diff_before(goals[e["team"]["name"]], e["index"])) == state]
        kept.append(Match(match.match_id, match.stage, events, match.intervals, match.starters))
    return kept


def pooled_value(per_match: pd.DataFrame) -> tuple[float, float, float]:
    numerator, denominator = per_match["numerator"].sum(), per_match["denominator"].sum()
    return (numerator / denominator if denominator else np.nan), numerator, denominator


def robustness_rows(
    matches: list[Match],
    by_state: dict[str, list[Match]],
    spec: MetricSpec,
    per_match: pd.DataFrame,
    row: pd.Series,
) -> list[dict]:
    player, median = row["player"], row["median"]
    own = per_match[(per_match["team"] == TEAM) & (per_match["player"] == player)]
    side = np.sign(row["value"] - median)
    base = {"metric": spec[0], "player": player, "group": row["group"], "full_value": row["value"], "peer_median": median}
    rows: list[dict] = []

    def add(split: str, level: str, frame: pd.DataFrame, minutes: float | None) -> None:
        value, numerator, denominator = pooled_value(frame)
        changes = bool(not np.isnan(value) and np.sign(value - median) != side)
        rows.append(
            {**base, "split": split, "level": level, "value": value, "numerator": numerator,
             "denominator": denominator, "minutes": minutes, "side_changes": changes}
        )

    for match_id in own.loc[own["denominator"] > 0, "match_id"]:
        add("leave_one_out", str(match_id), own[own["match_id"] != match_id], None)
    minutes = state_minutes_of(matches, TEAM, player)
    for state in STATES:
        frame = build_per_match(by_state[state], spec)
        frame = frame[(frame["team"] == TEAM) & (frame["player"] == player)]
        add("game_state", state, frame, sum(v for (_, s), v in minutes.items() if s == state))
    for stage in STAGE_LEVELS:
        ids = {m.match_id for m in matches if m.stage == stage}
        played = sum(v for (i, _), v in minutes.items() if i in ids)
        add("stage", stage, own[own["match_id"].isin(ids)], played)
    return rows


def shot_context(matches: list[Match], look: Lookups) -> tuple[pd.DataFrame, pd.DataFrame]:
    shots, context = [], []
    for match in matches:
        for event in match.events:
            if "player" not in event or event["team"]["name"] != TEAM:
                continue
            part = "regular" if event["period"] in REGULAR_PERIODS else "extra_time"
            key = {"player": event["player"]["name"], "time": part, "match_id": match.match_id}
            if look.open_shot(event):
                shots.append({**key, "xg": shot_xg(event)})
            if look.set_piece_shot(event):
                context.append({**key, "category": "set_piece_shot", "xg": shot_xg(event)})
            if is_penalty_shot(event):
                context.append({**key, "category": "penalty", "xg": shot_xg(event)})
            if look.set_piece_key_pass(event):
                context.append({**key, "category": "set_piece_key_pass", "xg": np.nan})
    open_shots = pd.DataFrame(shots).groupby(["player", "time"])["xg"].agg(shots="size", xg_sum="sum", xg_max="max")
    open_shots["largest_shot_share_of_xg"] = open_shots["xg_max"] / open_shots["xg_sum"]
    set_pieces = (
        pd.DataFrame(context)
        .groupby(["player", "time", "category"])
        .agg(n=("match_id", "size"), xg_sum=("xg", "sum"), matches=("match_id", "nunique"))
    )
    return open_shots.reset_index(), set_pieces.reset_index()


def extra_time_table(matches: list[Match], specs: list[MetricSpec]) -> pd.DataFrame:
    frames = []
    for spec in specs:
        per_match = build_per_match(matches, spec, EXTRA_TIME_PERIODS)
        pooled = per_match[per_match["team"] == TEAM].groupby("player", as_index=False)[["numerator", "denominator"]].sum()
        pooled["value"] = pooled["numerator"] / pooled["denominator"].where(pooled["denominator"] > 0)
        frames.append(pooled.assign(metric=spec[0], time="extra_time"))
    return pd.concat(frames, ignore_index=True)


PLAYER_GLOSSARY = (
    "https://support.hudl.com/s/article/event-data-glossary-player-metrics"
    "?language=en_US&topic=Statsbomb_Global_Football_Data_Glossary"
)
DEFINITIONS = (
    ("shot_share", "share", "Player open-play non-penalty shots / team open-play non-penalty shots while on pitch", "StatsBomb (share of team: own)", f'StatsBomb "Shots": non-penalty shots a player takes. The share is our own ratio. {PLAYER_GLOSSARY}'),
    ("np_xg_share", "share", "Same shots weighted by shot.statsbomb_xg", "StatsBomb (share of team: own)", f'StatsBomb "xG": non-penalty expected goals of the player. The share is our own ratio. {PLAYER_GLOSSARY}'),
    ("np_xg_per_shot", "rate", "Mean statsbomb_xg of the player's open-play non-penalty shots, min 15 shots", "StatsBomb", f'StatsBomb "xG/Shot": average non-penalty xG per shot. {PLAYER_GLOSSARY}'),
    ("key_pass_share", "share", "Open-play passes with shot_assist or goal_assist whose linked shot is open play / team's, while on pitch", "StatsBomb (share of team: own)", f'StatsBomb "Key Passes": passes that create shots for teammates. Flags in StatsBomb Open Data Events v4.0.0. The share is our own ratio. {PLAYER_GLOSSARY}'),
    ("xg_assisted_share", "share", "Same passes weighted by the xG of the linked shot (shot.key_pass_id)", "StatsBomb xG Assisted (share of team: own)", f'StatsBomb "xG Assisted": the xG of the assisted shot. The share is our own ratio. {PLAYER_GLOSSARY}'),
    ("box_touch_share", "share", "Touches at x>=102, 18<=y<=62: completed or offside pass, completed dribble, won tackle, interception, clearance, open-play shot, block, goalkeeper, completed receipt; carries not counted", "StatsBomb touches (share of team: own)", f'StatsBomb "Touches in Box": successful touches inside the box, shots included. The share is our own ratio. {PLAYER_GLOSSARY}'),
    ("box_entry_share", "share", "Completed passes and carries starting outside the box and ending inside it / team's; dribble events have no end location (movement is in carries)", "StatsBomb Passes Into Box + own carries", f'StatsBomb "Passes Into Box": successful passes into the box from outside it. Carries and the share are our own additions. {PLAYER_GLOSSARY}'),
    ("dribble_success", "rate", "Completed dribbles / dribble attempts, min 15", "StatsBomb Dribble%", f'StatsBomb "Dribble%": percentage of dribbles that were successful. {PLAYER_GLOSSARY}'),
    ("dribble_share", "share", "Player dribble attempts / team dribble attempts while on pitch", "own", "Our own ratio, given in full in the definition column; src/players_threat.py"),
    ("shot_involvement_share", "share", "Player took the open-play shot or made its key pass / team open-play shots while on pitch", "own", "Our own ratio, given in full in the definition column; src/players_threat.py"),
    (RECEIPT_METRIC, "rate", "Mean distance (StatsBomb units) to nearest visible opponent incl. keeper at completed open-play receipts with x>=80 and valid 360 perspective, min 15", "own", "src/final_third_attack_360.py frame_has_valid_perspective"),
    (SHOT_DEFENDERS_METRIC, "rate", "Mean outfield opponents inside the shot-to-posts triangle at open-play shots (event data shot.freeze_frame, not the 360 files), min 15", "own", "src/final_third_attack_360.py"),
)
EXCLUSIONS = (
    "Regular time only (periods 1-2); penalties; possessions with play_pattern From Corner or From Free Kick; "
    "passes of type Corner, Free Kick, Throw-in, Goal Kick, Kick Off and their receipts; shots not of type Open Play. "
    "Possessions From Throw In, Goal Kick, Keeper, Counter stay after the delivery."
)


def definitions_table() -> pd.DataFrame:
    table = pd.DataFrame(DEFINITIONS, columns=["metric", "kind", "definition", "source", "doc"])
    return table.assign(exclusions=EXCLUSIONS)


def export() -> None:
    matches = load_matches()
    players = player_minutes(matches)
    look = Lookups(matches)
    values = measure_values(matches, look)
    specs = metric_specs(look) + [measure_spec(metric, values[metric]) for metric in CONTEXT_METRICS]
    coverage = coverage_table(matches, values, players)
    by_state = {state: state_matches(matches, state) for state in STATES}
    evaluated, peers, per_matches, peer_values, robustness = [], [], [], [], []
    for spec in specs:
        metric, kind, proportion = spec[:3]
        per_match = build_per_match(matches, spec)
        result = evaluate_metric(per_match, players, BLOCK, metric, kind, proportion)
        flags = coverage[(coverage["metric"] == metric) & (coverage["team"] == TEAM)].set_index("player")["context_only"]
        result["context_only"] = result["player"].map(flags).eq(True)
        evaluated.append(result)
        peers.append(peer_standouts(per_match, players, BLOCK, metric, kind))
        per_matches.append(per_match[per_match["team"] == TEAM].assign(metric=metric))
        peer_values.append(peer_distribution(per_match, players, kind).assign(metric=metric))
        for _, row in result[result["standout_main"] | result["standout_strict"]].iterrows():
            robustness.extend(robustness_rows(matches, by_state, spec, per_match, row))
    evaluated_all = pd.concat(evaluated, ignore_index=True)
    peers_all = pd.concat(peers, ignore_index=True)
    checks = [chance_check(evaluated_all, peers_all).assign(metric="all")]
    checks += [chance_check(e, p).assign(metric=e["metric"].iloc[0]) for e, p in zip(evaluated, peers)]
    open_shots, set_pieces = shot_context(matches, look)
    evaluated_all.to_csv(output("evaluated"), index=False)
    pd.concat(per_matches).to_csv(output("per_match"), index=False)
    pd.concat(peer_values).to_csv(output("peers"), index=False)
    peers_all.to_csv(output("peer_standouts"), index=False)
    pd.DataFrame(robustness).to_csv(output("robustness"), index=False)
    coverage.to_csv(output("360"), index=False)
    pd.concat(checks).to_csv(output("chance_check"), index=False)
    definitions_table().to_csv(output("definitions"), index=False)
    open_shots.to_csv(output("shot_xg"), index=False)
    set_pieces.to_csv(output("set_pieces"), index=False)
    extra_time_table(matches, specs).to_csv(output("extra_time"), index=False)


if __name__ == "__main__":
    export()
