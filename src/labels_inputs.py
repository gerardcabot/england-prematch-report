from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import pandas as pd

import attacking_transition
import central_circulation
import defensive_block
import defensive_final_third
import defensive_transition
import final_third_attack
import players_connections
import players_defending
import players_pressure_target
import players_threat
import possession_style
import report_build_up
import rivals_chances
import rivals_pressing
import set_piece_corners
import set_piece_free_kicks
import set_piece_throw_ins
from build_up import FINAL_THIRD_X, OWN_THIRD_X, build_possessions, is_long_wyscout, load_match, match_teams
from download_data import all_match_ids
from england_positions import TEAM
from final_third_attack import assist_type_of, in_box, is_penalty, pass_type_name
from final_third_attack_360 import KEEPER_POSITION, triangle_contains
from goals import LEFT_WIDE, RIGHT_WIDE, WIDE_KINDS, is_loose_gain, is_received_pass, set_piece_shots
from lineup import dominant_feet, foot_of
from players_common import MIN_MINUTES, Match, load_matches, per_match_ratio, player_minutes
from possession_style import NON_REGAIN_PLAY_PATTERNS, REGULAR_PERIODS, controlled_point, is_restart_pass
from possession_style_extras import LONG_POSSESSION_PASSES, lane_name
from rivals_common import RIVAL_NAMES
from set_pieces import timestamp_seconds

Ceiling = Literal["post_hoc", "no_reference", "count"]
Values = dict[str, tuple[float, int]]

OPPOSITE_SIDE = {"left": "right", "centre": "centre", "right": "left"}
SET_PIECE_PATTERNS = ("From Corner", "From Free Kick", "Other")
OPPONENT_HALF_X = 60.0
LONG_KICK_OFF_YARDS = 35.0
SHOT_TAGS = ("box_ball_wide_right", "last_wide_right", "loose_ball", "long_possession", "cross_assist", "clear_shot")


@dataclass(frozen=True)
class Finding:
    metric: str
    name: str
    kind: Literal["team", "player", "rivals", "none"]
    source: str = ""
    field: str = ""
    player: str | None = None
    ceiling: Ceiling | None = None


@dataclass(frozen=True)
class Evidence:
    matches: pd.DataFrame
    others: pd.DataFrame
    elsewhere: pd.DataFrame | None = None


def _regular(table: pd.DataFrame) -> pd.DataFrame:
    return table[table["period"].isin(REGULAR_PERIODS)]


def _grid() -> pd.DataFrame:
    return pd.DataFrame(
        [
            (match_id, team, opponent)
            for match_id in all_match_ids()
            for team, opponent in zip(match_teams()[match_id], reversed(match_teams()[match_id]))
        ],
        columns=["match_id", "team", "opponent"],
    )


def _complete(rows: pd.DataFrame) -> pd.DataFrame:
    sums = rows.groupby(["match_id", "team"], as_index=False)[["total", "n"]].sum()
    return _grid().merge(sums, on=["match_id", "team"], how="left").fillna({"total": 0.0, "n": 0.0})


def _flagged(rows: pd.DataFrame, flag: pd.Series) -> pd.DataFrame:
    return _complete(rows[["match_id", "team"]].assign(total=flag.astype(float), n=1.0))


def _by_match(compute: Callable[[int, str], Values]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"match_id": match_id, "team": team, "metric": metric, "value": value, "n": n}
            for match_id, team in _grid()[["match_id", "team"]].itertuples(index=False)
            for metric, (value, n) in compute(match_id, team).items()
            if n and not pd.isna(value)
        ]
    )


def _cells(table: pd.DataFrame, column: str = "team") -> Callable[[int, str], pd.DataFrame]:
    groups = dict(tuple(_regular(table).groupby(["match_id", column])))
    return lambda match_id, team: groups.get((match_id, team), table.iloc[0:0])


def _minutes(table: pd.DataFrame) -> Callable[[int, str], float]:
    cell = _cells(table)
    return lambda match_id, team: float(cell(match_id, team)["minutes"].sum())


def _match_rows(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows).assign(match_id=lambda d: d["split_value"].astype(int))


def _possession_style() -> pd.DataFrame:
    possessions, passes, minutes = possession_style.build_tables()
    seen = possession_style.perspective_passes(passes)
    specs = [s for s in possession_style.split_specs(all_match_ids()) if s[0] == "match"]
    return _match_rows([row for s in specs for row in possession_style.rows_for_spec(*s, possessions, seen, minutes)])


def _central_circulation() -> pd.DataFrame:
    actions, minutes, _ = central_circulation.build_tables()
    specs = [s for s in central_circulation.split_specs(all_match_ids()) if s[0] == "match"]
    return _match_rows([row for s in specs for row in central_circulation.rows_for_spec(*s, actions, minutes)])


def _final_third_attack() -> pd.DataFrame:
    tables = final_third_attack.build_tables()
    specs = [s for s in final_third_attack.split_specs(all_match_ids()) if s[0] == "match"]
    return _match_rows([row for s in specs for row in final_third_attack.rows_for_spec(*s, tables)])


def _attacking_transition() -> pd.DataFrame:
    recoveries, possessions, _ = attacking_transition.build_tables()
    types = tuple(sorted(recoveries["how"].unique()))
    won, owned = _cells(recoveries), _cells(possessions)
    return _by_match(lambda m, t: attacking_transition.team_metrics(won(m, t), owned(m, t), types, True))


def _defensive_block() -> pd.DataFrame:
    cells = [_cells(table) for table in defensive_block.build_tables()[:3]]
    return _by_match(lambda m, t: defensive_block.team_metrics(*(cell(m, t) for cell in cells)))


@lru_cache(maxsize=1)
def _final_third_tables() -> dict[str, pd.DataFrame]:
    return defensive_final_third.build_tables()


def _defensive_final_third() -> pd.DataFrame:
    cells = [_cells(_final_third_tables()[name]) for name in ("poss", "entries", "shots", "passes", "duels")]
    return _by_match(lambda m, t: defensive_final_third.team_metrics(*(cell(m, t) for cell in cells)))


@lru_cache(maxsize=1)
def _loss_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    losses, presses, possessions, minutes, _ = defensive_transition.build_tables()
    return losses[~losses["excluded_ball_drop"]], presses, possessions, minutes


def _defensive_transition() -> pd.DataFrame:
    losses, presses, possessions, minutes = _loss_tables()
    types = sorted(losses["loss_type"].unique())
    lost, pressed, owned, played = _cells(losses), _cells(presses), _cells(possessions), _minutes(minutes)
    return _by_match(
        lambda m, t: defensive_transition.team_metrics(lost(m, t), pressed(m, t), len(owned(m, t)), played(m, t), types)
    )


def _corners_against() -> pd.DataFrame:
    corners, minutes = set_piece_corners.build_tables()
    faced, played = _cells(corners, "opponent"), _minutes(minutes)
    return _by_match(lambda m, t: set_piece_corners.corner_metrics(faced(m, t), played(m, t)))


def _attacking_free_kicks() -> pd.DataFrame:
    kicks, possessions, minutes, _ = set_piece_free_kicks.build_tables()
    taken, owned = (_cells(table[table["side"] == "for"]) for table in (kicks, possessions))
    played = _minutes(minutes)

    def compute(match_id: int, team: str) -> Values:
        every = taken(match_id, team)
        chosen = every[every["is_attacking_free_kick"].astype(bool)]
        return set_piece_free_kicks.team_metrics(chosen, len(every), len(owned(match_id, team)), played(match_id, team))

    return _by_match(compute)


def _throw_ins() -> pd.DataFrame:
    throws, minutes, _ = set_piece_throw_ins.build_tables()
    taken, played = _cells(throws), _minutes(minutes)
    return _by_match(lambda m, t: set_piece_throw_ins.throw_metrics(taken(m, t), played(m, t)))


def _build_up() -> pd.DataFrame:
    data = _cells(report_build_up.with_rule(build_possessions(), "wyscout"))

    def compute(match_id: int, team: str) -> Values:
        rows = data(match_id, team)
        counted = {name: (kind, *metric(rows)) for name, kind, metric in report_build_up.metrics()}
        return {name: (report_build_up.value_of(kind, total, n), n) for name, (kind, total, n) in counted.items()}

    return _by_match(compute)


MODULES: dict[str, Callable[[], pd.DataFrame]] = {
    "possession_style": _possession_style,
    "central_circulation": _central_circulation,
    "final_third_attack": _final_third_attack,
    "attacking_transition": _attacking_transition,
    "defensive_block": _defensive_block,
    "defensive_final_third": _defensive_final_third,
    "defensive_transition": _defensive_transition,
    "corners_against": _corners_against,
    "attacking_free_kicks": _attacking_free_kicks,
    "throw_ins": _throw_ins,
    "build_up": _build_up,
}


@lru_cache(maxsize=None)
def _module_rows(module: str) -> pd.DataFrame:
    return MODULES[module]()


def _module_table(module: str, metric: str) -> pd.DataFrame:
    rows = _module_rows(module)
    rows = rows[(rows["metric"] == metric) & (rows["n"] > 0)]
    if rows.empty:
        raise ValueError(f"No rows for {module}: {metric}")
    return _complete(rows.assign(total=rows["value"] * rows["n"]))


def _first_half_changes(_: str) -> pd.DataFrame:
    rows = _grid()
    counts = [
        sum(e["type"]["name"] == "Substitution" and e["period"] == 1 and e["team"]["name"] == team for e in load_match(match_id))
        for match_id, team in rows[["match_id", "team"]].itertuples(index=False)
    ]
    return rows.assign(total=pd.Series(counts, dtype=float), n=1.0)


@lru_cache(maxsize=1)
def _route_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    entries = _final_third_tables()["entries"]
    found = {key: rows.sort_values("index") for key, rows in entries[entries["zone"] == "f3"].groupby(["match_id", "opponent", "period", "possession"])}
    possessions, rows = [], []
    for match_id in all_match_ids():
        for part in attacking_transition.match_parts(load_match(match_id)):
            if part["period"] not in REGULAR_PERIODS or part["play_pattern"] in SET_PIECE_PATTERNS:
                continue
            base = {"match_id": match_id, "team": part["owner"]}
            possessions.append(base)
            own = found.get((match_id, part["owner"], part["period"], part["possession"]))
            if own is None:
                continue
            shots = [e for e in part["owner_events"] if e["type"]["name"] == "Shot" and not is_penalty(e)]
            limits = [*own["index"].tolist()[1:], float("inf")]
            for order, (entry, limit) in enumerate(zip(own.itertuples(), limits)):
                linked = [e["shot"]["statsbomb_xg"] for e in shots if entry.index < e["index"] < limit]
                rows.append(
                    {
                        **base,
                        "first": order == 0,
                        "start": OPPOSITE_SIDE[defensive_final_third.SIDE_OF_LANE[entry.lane]],
                        "end": OPPOSITE_SIDE[defensive_final_third.SIDE_OF_LANE[entry.end_lane]],
                        "entries": 1.0,
                        "shots": float(len(linked)),
                        "np_xg": float(sum(linked)),
                        "with_shot": float(bool(linked)),
                    }
                )
    return pd.DataFrame(possessions), pd.DataFrame(rows)


def _routes(metric: str) -> pd.DataFrame:
    possessions, entries = _route_tables()
    route, measure = metric.split("|")
    chosen = {
        "centre": entries["start"] == "centre",
        "centre_to_right": (entries["start"] == "centre") & (entries["end"] == "right"),
        "to_right": entries["end"] == "right",
    }[route]
    if measure == "share_of_first":
        first = entries[entries["first"]]
        return _flagged(first, chosen[first.index])
    if measure == "share_to_right":
        return _flagged(entries[chosen], entries.loc[chosen, "end"] == "right")
    if measure == "with_shot":
        return _flagged(entries[chosen], entries.loc[chosen, "with_shot"])
    counted = _flagged(possessions, pd.Series(0.0, index=possessions.index))
    totals = _complete(entries[chosen].assign(total=100 * entries.loc[chosen, measure], n=0.0))
    return counted.assign(total=totals["total"])


def _ball_wins(metric: str) -> pd.DataFrame:
    if metric == "report":
        rows, _ = rivals_chances.metric_rows(rivals_chances.feature_table())
        rows = rows[rows["metric"] == "yield_recovery_start"]
        return _complete(rows.rename(columns={"numerator": "total", "denominator": "n"}))
    rows = []
    for match_id in all_match_ids():
        parts = attacking_transition.match_parts(load_match(match_id))
        for position, part in enumerate(parts):
            if (
                part["period"] in REGULAR_PERIODS
                and not is_restart_pass(part["first_owner"])
                and part["play_pattern"] not in NON_REGAIN_PLAY_PATTERNS
                and attacking_transition.is_recovery(parts, position)
            ):
                shot = any(e["type"]["name"] == "Shot" and not is_penalty(e) for e in part["owner_events"])
                rows.append({"match_id": match_id, "team": part["owner"], "shot": shot})
    table = pd.DataFrame(rows)
    return _flagged(table, table["shot"])


@lru_cache(maxsize=1)
def _short_build_ups() -> pd.DataFrame:
    rows = []
    for match_id in all_match_ids():
        parts = attacking_transition.match_parts(load_match(match_id))
        for position, part in enumerate(parts):
            if part["period"] not in REGULAR_PERIODS or part["play_pattern"] in SET_PIECE_PATTERNS:
                continue
            if part["first_counted"]["location"][0] >= OWN_THIRD_X:
                continue
            first_pass = next((e["pass"] for e in part["owner_events"] if e["type"]["name"] == "Pass"), None)
            if first_pass is None or is_long_wyscout(first_pass["length"], first_pass["height"]["name"]):
                continue
            defending = next(team for team in match_teams()[match_id] if team != part["owner"])
            following = parts[position + 1] if position + 1 < len(parts) else None
            action = defensive_block.first_action(part, following, defending, defensive_block.is_main_action)
            points = [p for p in map(controlled_point, part["owner_events"]) if p is not None]
            rows.append(
                {
                    "match_id": match_id,
                    "team": defending,
                    "challenged": action is not None,
                    "final_third": any(p[0] >= FINAL_THIRD_X for p in points),
                }
            )
    return pd.DataFrame(rows)


def _build_ups_faced(metric: str) -> pd.DataFrame:
    return _flagged(_short_build_ups(), _short_build_ups()[metric])


@lru_cache(maxsize=1)
def _high_visits() -> pd.DataFrame:
    visits = rivals_pressing.build_tables()["visits"]
    return visits[(visits["variant"] == "40m") & (visits["zone"] == "high") & ~visits["already_final"]]


def _reach_from_own_end(metric: str) -> pd.DataFrame:
    visits = _high_visits()
    visits = visits[visits["pressed"] == (metric == "pressed")]
    return _flagged(visits.assign(team=visits["opponent"]), visits["final_third"])


def _losses_with_shot(third: str) -> pd.DataFrame:
    losses = _regular(_loss_tables()[0])
    losses = losses[losses["loss_third"] == third]
    return _flagged(losses, losses["opp_shot_20s"])


def _starts_with_loose_ball(own: list[dict], last_index: int) -> bool:
    gains = (e for e in reversed(own) if e["index"] <= last_index and (is_loose_gain(e) or is_received_pass(e)))
    gain = next(gains, None)
    return gain is not None and is_loose_gain(gain)


def _last_box_ball_lane(before: list[dict]) -> str | None:
    lane = None
    for event in before:
        kind = event["type"]["name"].lower()
        if kind in ("pass", "carry") and not in_box(event["location"][:2]) and in_box(event[kind]["end_location"][:2]):
            lane = lane_name(event["location"][1])
    return lane


def _last_wide_lane(before: list[dict]) -> str | None:
    lanes = [
        lane_name(e["location"][1])
        for e in before
        if e["type"]["name"] in WIDE_KINDS and e["location"][0] >= OPPONENT_HALF_X
    ]
    return next((lane for lane in reversed(lanes) if lane in (LEFT_WIDE, RIGHT_WIDE)), None)


def _has_clear_sight(shot: dict) -> bool:
    frame = shot["shot"].get("freeze_frame")
    if frame is None:
        return False
    apex = tuple(shot["location"][:2])
    defenders = [p["location"] for p in frame if not p["teammate"] and p["position"]["name"] != KEEPER_POSITION]
    return not any(triangle_contains(tuple(p[:2]), apex) for p in defenders)


def _shot_row(shot: dict, events: list[dict], set_pieces: dict[str, str]) -> dict:
    key = (shot["team"]["name"], shot["period"], shot["possession"])
    own = [e for e in events if e["index"] <= shot["index"] and (e["team"]["name"], e["period"], e["possession"]) == key]
    before = [e for e in own if e["index"] < shot["index"]]
    key_pass = next((e for e in events if e["id"] == shot["shot"].get("key_pass_id")), None)
    counter = "counter" if shot["play_pattern"]["name"] == "From Counter" else "open_play"
    return {
        "team": key[0],
        "xg": shot["shot"]["statsbomb_xg"],
        "origin": set_pieces.get(shot["id"], counter),
        "box_ball_wide_right": _last_box_ball_lane(before) == RIGHT_WIDE,
        "last_wide_right": _last_wide_lane(before) == RIGHT_WIDE,
        "loose_ball": _starts_with_loose_ball(own, (key_pass or shot)["index"]),
        "long_possession": sum(e["type"]["name"] == "Pass" for e in own) >= LONG_POSSESSION_PASSES,
        "cross_assist": key_pass is not None and assist_type_of(key_pass["pass"]) == "cross",
        "clear_shot": _has_clear_sight(shot),
    }


@lru_cache(maxsize=1)
def _shot_rows() -> pd.DataFrame:
    rows = []
    for match_id in all_match_ids():
        events = load_match(match_id)
        set_pieces = {shot_id: kind for shot_id, (kind, _) in set_piece_shots(events).items()}
        rows += [
            {"match_id": match_id, **_shot_row(e, events, set_pieces)}
            for e in events
            if e["type"]["name"] == "Shot" and e["period"] in REGULAR_PERIODS and not is_penalty(e)
        ]
    return pd.DataFrame(rows).merge(_grid(), on=["match_id", "team"])


def _regular_minutes(match_id: int) -> float:
    ends: dict[int, float] = {}
    for event in load_match(match_id):
        if event["type"]["name"] == "Half End" and event["period"] in REGULAR_PERIODS:
            ends[event["period"]] = max(ends.get(event["period"], 0.0), timestamp_seconds(event))
    return sum(ends.values()) / 60


def _shots(metric: str) -> pd.DataFrame:
    side, measure = metric.split("|")
    shots = _shot_rows()
    shots = shots.assign(team=shots["team" if side == "for" else "opponent"])
    if measure in SHOT_TAGS:
        return _flagged(shots, shots[measure])
    chosen = shots[shots["origin"] == measure]
    table = _complete(chosen.assign(total=90 * chosen["xg"], n=0.0))
    return table.assign(n=table["match_id"].map({m: _regular_minutes(m) for m in all_match_ids()}))


def _kick_offs(_: str) -> pd.DataFrame:
    rows = []
    for match_id in all_match_ids():
        events = load_match(match_id)
        for position, event in enumerate(events):
            if event["period"] not in REGULAR_PERIODS or event["type"]["name"] != "Pass" or pass_type_name(event["pass"]) != "Kick Off":
                continue
            team = event["team"]["name"]
            following = next((e for e in events[position + 1 :] if e["type"]["name"] == "Pass" and e["team"]["name"] == team), None)
            if following is not None and following["possession"] == event["possession"]:
                rows.append({"match_id": match_id, "team": team, "long": following["pass"]["length"] >= LONG_KICK_OFF_YARDS})
    table = pd.DataFrame(rows)
    return _flagged(table, table["long"])


SOURCES: dict[str, Callable[[str], pd.DataFrame]] = {
    "first_half_changes": _first_half_changes,
    "routes": _routes,
    "ball_wins": _ball_wins,
    "build_ups_faced": _build_ups_faced,
    "reach_from_own_end": _reach_from_own_end,
    "losses_with_shot": _losses_with_shot,
    "shots": _shots,
    "kick_offs": _kick_offs,
}


@lru_cache(maxsize=1)
def _squads() -> tuple[list[Match], pd.DataFrame]:
    matches = load_matches()
    return matches, player_minutes(matches)


@lru_cache(maxsize=1)
def _dominant_feet() -> dict[tuple[str, str], str]:
    return dominant_feet(_squads()[0])


def _uses_dominant_foot(event: dict) -> bool:
    foot = foot_of(event)
    return foot is not None and foot == _dominant_feet()[event["team"]["name"], event["player"]["name"]]


def _free_forward_pass(event: dict) -> bool:
    return players_pressure_target.is_forward_pass(event) and players_pressure_target.is_free_pass(event)


@lru_cache(maxsize=1)
def _connection_metrics() -> dict[str, players_connections.Metric]:
    return {m.name: m for m in players_connections.metrics_of(players_connections.receipt_index(_squads()[0]))}


@lru_cache(maxsize=None)
def _player_rows(metric: str) -> pd.DataFrame:
    matches, _ = _squads()
    look = players_threat.Lookups(matches)
    target = players_pressure_target
    flags = {
        "own_third_pass_share": (target.is_own_third_pass, target.is_own_third_pass, False),
        "shot_involvement_share": (look.shot_involvement, look.open_shot, False),
        "box_entry_share": (look.box_entry, look.box_entry, False),
        "pressure_share": (players_defending.is_pressure, players_defending.is_pressure, False),
        "turnover_share": (_is_turnover, _is_turnover, False),
        "pressured_pass_share": (target.is_pressed_pass, target.is_open_pass, True),
        "pressured_pass_completion": (target.completed(target.is_pressed_pass), target.is_pressed_pass, True),
        "forward_free_completion": (target.completed(_free_forward_pass), _free_forward_pass, True),
        "dominant_foot_share": (_uses_dominant_foot, lambda e: foot_of(e) is not None, True),
        "loss_rate": (target.is_loss, target.is_ball_action, True),
    }
    if metric in flags:
        rows = per_match_ratio(matches, *flags[metric])
    else:
        rows = _connection_metrics()[metric].build(matches, REGULAR_PERIODS)
    return rows.rename(columns={"numerator": "total", "denominator": "n"})


def _is_turnover(event: dict) -> bool:
    return event["type"]["name"] == "Miscontrol" or players_pressure_target.is_failed_dribble(event)


def _player_evidence(metric: str, player: str) -> Evidence:
    rows = _player_rows(metric).merge(_squads()[1][["team", "player", "group", "minutes_regular"]], on=["team", "player"])
    own = rows[(rows["team"] == TEAM) & (rows["player"] == player) & (rows["n"] > 0)]
    if own.empty:
        raise ValueError(f"No rows for {player}: {metric}")
    england_matches = _grid().loc[lambda d: d["team"] == TEAM, "match_id"]
    others = rows[
        (rows["team"] != TEAM)
        & (rows["group"] == own["group"].iloc[0])
        & (rows["minutes_regular"] >= MIN_MINUTES)
        & ~rows["match_id"].isin(england_matches)
    ]
    return Evidence(
        own.assign(unit=player)[["unit", "total", "n"]],
        others.assign(unit=others["team"] + "|" + others["player"])[["unit", "total", "n"]],
    )


def evidence_for(finding: Finding) -> Evidence | None:
    if finding.kind == "none":
        return None
    if finding.kind == "player":
        return _player_evidence(finding.field, finding.player)
    source = SOURCES.get(finding.source)
    table = source(finding.field) if source else _module_table(finding.source, finding.field)
    table = table.rename(columns={"team": "unit"})
    others = table[(table["unit"] != TEAM) & (table["opponent"] != TEAM)]
    if finding.kind == "team":
        return Evidence(table[table["unit"] == TEAM], others)
    faced = table[table["opponent"] == TEAM].set_index("unit").loc[list(RIVAL_NAMES)].reset_index()
    return Evidence(faced, others, others[others["unit"].isin(RIVAL_NAMES)])


def _team(metric: str, name: str, source: str, field: str = "", ceiling: Ceiling | None = None) -> Finding:
    return Finding(metric, name, "team", source, field, None, ceiling)


def _rivals(metric: str, name: str, field: str, ceiling: Ceiling | None = "post_hoc", source: str = "routes") -> Finding:
    return Finding(metric, name, "rivals", source, field, None, ceiling)


def _player(player: str, field: str) -> Finding:
    return Finding(f"{player.split()[-1].lower()}_{field}", f"{player}: {field}", "player", "players", field, player)


def _unmeasured(metric: str, name: str, ceiling: Ceiling) -> Finding:
    return Finding(metric, name, "none", ceiling=ceiling)


REPORT_FINDINGS = (
    _team("entries_end_wide_right", "Entries ending wide right", "central_circulation", "entry_end_lane_share_all_wide_right"),
    _unmeasured("pressed_v_unpressed", "Pressed v unpressed reach final third", "no_reference"),
    _rivals("rivals_centre_entries_per_100", "Rivals enter from the centre per 100", "centre|entries"),
    _team("changes_before_half_time", "Changes before half-time per match", "first_half_changes"),
    _team("forward_passes", "Forward passes", "possession_style", "share_direction_forward"),
    _team("possessions_10_plus_passes", "Possessions of 10+ passes", "possession_style", "share_pass_band_10_plus"),
    _team("goal_kicks_long", "Goal kicks long", "build_up", "goal_kick_long"),
    _team("long_first_passes_right", "Long first passes to the right", "build_up", "long_to_right_lane"),
    _player("Bukayo Saka", "progressive_pass_share"),
    _player("Kyle Walker", "deep_progression_share"),
    _unmeasured("walker_to_saka_passes", "Walker to Saka progressive passes", "no_reference"),
    _team("box_entries_wide_left", "Box entries starting wide left", "final_third_attack", "entry_origin_lane_share_wide_left"),
    _team("np_xg_per_box_possession", "np xG per possession in the box", "final_third_attack", "entry_possession_np_xg"),
    _team("crosses_share", "Crosses over final-third passes", "final_third_attack", "cross_share_final_third_open_play"),
    _team("build_ups_challenged", "Rival build-ups challenged", "defensive_block", "a2_opposed_share"),
    _team("rivals_reach_final_third", "Rival possessions reaching final third", "defensive_block", "opp_reach_final_third_share"),
    _team("tackles_v_dribbled_past", "Tackles over tackles plus dribbled past", "defensive_final_third", "tackle_vs_dribbled_past_share"),
    _unmeasured("defensive_height_by_score", "Defensive height by score", "no_reference"),
    _team("ball_wins_reach_final_third", "Ball wins reaching final third in 15 s", "attacking_transition", "reach_final_third_15s"),
    _team("losses_rival_reaches_final_third", "Losses: rival reaches final third in 15 s", "defensive_transition", "opp_reach_final_third_15s"),
    _team("fast_attacks_right", "Fast attacks entering on the right", "attacking_transition", "entry_lane_share_right"),
    _unmeasured("losses_before_quick_shot", "Where the ball is lost before a quick shot", "no_reference"),
    _rivals("rivals_centre_entries_to_england_left", "Centre entries ending on England's left", "centre|share_to_right"),
    _rivals("rivals_ball_wins_with_shot", "Rival ball wins ending in a shot", "report", source="ball_wins"),
    _team("attacking_free_kicks_per_100", "Attacking free kicks won per 100", "attacking_free_kicks", "fk_per_100_possessions"),
    _team("attacking_free_kicks_with_shot", "Attacking free kicks with shot", "attacking_free_kicks", "shot_share"),
    _team("corners_against_with_shot", "Corners against with shot", "corners_against", "corners_with_shot_share"),
)

NEW_FINDINGS = (
    _team("box_entries_inside_left", "Box entries starting inside left", "final_third_attack", "entry_origin_lane_share_half_space_left"),
    _team("box_entries_wide_right", "Box entries starting wide right", "final_third_attack", "entry_origin_lane_share_wide_right"),
    _team("short_build_ups_challenged", "Short rival build-ups challenged", "build_ups_faced", "challenged", "post_hoc"),
    _team("short_build_ups_reach_final_third", "Short rival build-ups reaching final third", "build_ups_faced", "final_third", "post_hoc"),
    _team("reach_final_third_pressed", "Reach final third when pressed high", "reach_from_own_end", "pressed", "post_hoc"),
    _team("reach_final_third_not_pressed", "Reach final third when not pressed", "reach_from_own_end", "free", "post_hoc"),
    _team("middle_losses_with_rival_shot", "Middle-third losses with rival shot in 20 s", "losses_with_shot", "middle", "post_hoc"),
    _rivals("rivals_ball_wins_with_shot_recount", "Rival ball wins ending in a shot, corrected", "recount", source="ball_wins"),
    _rivals("rivals_centre_shots_per_100", "Centre: shots per 100", "centre|shots"),
    _rivals("rivals_centre_np_xg_per_100", "Centre: np xG per 100", "centre|np_xg"),
    _rivals("rivals_centre_entries_with_shot", "Centre: entries ending in a shot", "centre|with_shot"),
    _rivals("rivals_centre_to_left_entries_per_100", "Centre to England's left: entries per 100", "centre_to_right|entries"),
    _rivals("rivals_centre_to_left_shots_per_100", "Centre to England's left: shots per 100", "centre_to_right|shots"),
    _rivals("rivals_centre_to_left_np_xg_per_100", "Centre to England's left: np xG per 100", "centre_to_right|np_xg"),
    _rivals("rivals_first_entries_centre", "First entries from the centre", "centre|share_of_first"),
    _rivals("rivals_to_left_entries_per_100", "Any to England's left: entries per 100", "to_right|entries"),
    _rivals("rivals_to_left_shots_per_100", "Any to England's left: shots per 100", "to_right|shots", None),
    _rivals("rivals_to_left_np_xg_per_100", "Any to England's left: np xG per 100", "to_right|np_xg", None),
    _unmeasured("rivals_centre_v_wide_box", "Against England, centre reaches the box more than wide", "count"),
    _team("shots_box_ball_wide_right", "Shots: last ball into the box from wide right", "shots", "for|box_ball_wide_right", "post_hoc"),
    _team("shots_last_wide_right", "Shots: last wide action on the right", "shots", "for|last_wide_right", "post_hoc"),
    _team("shots_after_loose_ball", "Shots after a loose ball", "shots", "for|loose_ball", "post_hoc"),
    _team("shots_after_10_passes", "Shots after 10+ passes", "shots", "for|long_possession", "post_hoc"),
    _team("shots_assisted_by_cross", "Shots assisted by a cross", "shots", "for|cross_assist", "post_hoc"),
    _team("shots_against_clear", "Shots against with no defender in the way", "shots", "against|clear_shot", "post_hoc"),
    _team("shots_against_after_10_passes", "Shots against after 10+ passes", "shots", "against|long_possession", "post_hoc"),
    _team("xg_for_open_play", "xG per 90 for: open play", "shots", "for|open_play"),
    _team("xg_for_counter", "xG per 90 for: counter", "shots", "for|counter"),
    _team("xg_for_corner", "xG per 90 for: corner, 14 s", "shots", "for|corner"),
    _team("xg_for_free_kick", "xG per 90 for: free kick, 14 s", "shots", "for|free_kick"),
    _team("xg_against_open_play", "xG per 90 against: open play", "shots", "against|open_play"),
    _team("xg_against_counter", "xG per 90 against: counter", "shots", "against|counter"),
    _team("xg_against_corner", "xG per 90 against: corner, 14 s", "shots", "against|corner"),
    _team("xg_against_free_kick", "xG per 90 against: free kick, 14 s", "shots", "against|free_kick"),
    _unmeasured("goals_through_right", "Goals: all seven through the right", "count"),
    _unmeasured("goals_against_after_losses", "Goals against: two after losses near own goal", "count"),
    _unmeasured("no_goals_against_set_pieces", "No goals conceded from corners, free kicks or counters", "count"),
    _player("Jordan Pickford", "own_third_pass_share"),
    _player("Kyle Walker", "shot_involvement_share"),
    _player("John Stones", "pressured_pass_completion"),
    _player("Kieran Trippier", "dominant_foot_share"),
    _player("Declan Rice", "between_lines_receipt_rate"),
    _player("Kobbie Mainoo", "progressive_pass_share"),
    _player("Bukayo Saka", "box_entry_share"),
    _player("Jude Bellingham", "pressure_share"),
    _player("Phil Foden", "box_entry_share"),
    _player("Phil Foden", "between_lines_receipt_share"),
    _player("Harry Kane", "progressive_receipt_share"),
    _player("Kobbie Mainoo", "turnover_share"),
    _player("Kyle Walker", "dominant_foot_share"),
    _player("Kobbie Mainoo", "dominant_foot_share"),
    _player("Phil Foden", "dominant_foot_share"),
    _player("Marc Guehi", "dominant_foot_share"),
    _player("Kyle Walker", "forward_free_completion"),
    _player("Kyle Walker", "pressured_pass_share"),
    _player("Phil Foden", "pressured_pass_share"),
    _player("Kyle Walker", "between_lines_receipt_rate"),
    _player("Bukayo Saka", "between_lines_receipt_rate"),
    _player("Jude Bellingham", "loss_rate"),
    _player("Phil Foden", "loss_rate"),
    _player("John Stones", "loss_rate"),
    _player("Marc Guehi", "loss_rate"),
    _player("Kieran Trippier", "loss_rate"),
    _player("Kyle Walker", "loss_rate"),
    _team("throw_ins_kept", "Throw-ins kept 10 s", "throw_ins", "kept_10s"),
    _team("throw_ins_final_third_kept", "Throw-ins in final third kept 10 s", "throw_ins", "kept_10s_from_final"),
    _team("kick_offs_second_pass_long", "Kick-off: second pass long", "kick_offs", "", "post_hoc"),
    _unmeasured("corners_outswing_v_inswing", "Corners: outswing v inswing", "count"),
    _unmeasured("corners_against_depth", "Corners against: deeper v six-yard box", "count"),
    _unmeasured("corners_kane_first_contact", "Corners: direct, from the right, Kane first contact", "count"),
    _unmeasured("shapes_and_line_up", "Shapes, probable XI, Palmer off the bench", "count"),
)
