from bisect import bisect_right
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import defensive_block as db
import rivals_common as rc
from attacking_transition import OTHER_PLAY_PATTERN, is_in_play_start, live_elapsed, match_parts
from build_up import (
    FINAL_THIRD_X,
    METRES_PER_YARD,
    PROCESSED_DIR,
    is_long_wyscout,
    load_match,
    match_teams,
    stage_of,
    timestamp_seconds,
)
from defensive_pressing import (
    MatchKeys,
    aimed_players,
    is_challenge,
    receipt_flags,
    regain_flags,
    regained,
)
from defensive_transition import break_of, is_ball_drop_loss, loss_row
from download_data import all_match_ids
from england_positions import TEAM
from possession_style import FORWARD_ANGLE, REGULAR_PERIODS, controlled_point, is_restart_pass
from team_style import OWN_60_PCT_X, PITCH_LENGTH, is_defensive_action

DEFINITIONS_FILE = PROCESSED_DIR / "rivals_pressing_definitions.csv"
COMPARISON_FILE = PROCESSED_DIR / "rivals_pressing_comparison.csv"
VERDICT_FILE = PROCESSED_DIR / "rivals_pressing_verdict.csv"
CHANCE_FILE = PROCESSED_DIR / "rivals_pressing_chance.csv"
ZONES_FILE = PROCESSED_DIR / "rivals_pressing_zones.csv"
STATES_FILE = PROCESSED_DIR / "rivals_pressing_states.csv"
PLAYERS_FILE = PROCESSED_DIR / "rivals_pressing_players.csv"
CHART_FILE = db.CHECKS_DIR / "rivals_pressing.png"
RECOUNT_FILE = PROCESSED_DIR / "rivals_pressing_simple_recount.csv"

HIGH_TURNOVER_METRES = 40.0
HIGH_X = PITCH_LENGTH - HIGH_TURNOVER_METRES / METRES_PER_YARD
MIDDLE_START_X = 40.0
SHOT_SECONDS = 20.0
KEEP_SECONDS = 5.0
MAIN = "40m"
VARIANTS: dict[str, float] = {MAIN: HIGH_X, "x80": 80.0, "x60": 60.0}
ZONES = ("high", "middle", "own")
PRESS_ZONES = ("high", "middle")
FOCUS_PLAYERS = ("Stones", "Rice", "Walker", "Guehi", "Trippier", "Pickford")
POOLED = "7 rivals pooled"
OTHER_MATCHES = "7 rivals other matches"
FIELD = "23 teams without England matches"
RECOUNT_EVENTS = ("Pass", "Carry", "Ball Receipt*", "Shot", "Dribble")
RECOUNT_HIGH_X = HIGH_TURNOVER_METRES / METRES_PER_YARD
RECOUNT_FINAL_X = 80.0


@dataclass(frozen=True)
class Metric:
    name: str
    zones: tuple[str, ...]
    family: str
    direction: int
    frame: str
    numerator: str
    denominator: str
    definition: str
    source: str


METRICS: tuple[Metric, ...] = (
    Metric("aggression", ("all",) + ZONES, "frequency", rc.HIGHER, "receipts", "pressed", "one",
           "Share of opponent completed receipts in the zone tackled, fouled or pressured within 2 s", "StatsBomb Aggression (linking rule ours)"),
    Metric("pressure_share", ZONES[:2], "frequency", rc.HIGHER, "pressures", "in_zone", "one",
           "Share of the team's pressures made in the zone", "ours"),
    Metric("pressure_share", ZONES[2:], "frequency", rc.LOWER, "pressures", "in_zone", "one",
           "Share of the team's pressures made in the own third", "ours"),
    Metric("ppda", ("all",), "frequency", rc.LOWER, "ppda", "passes", "actions",
           "Opponent passes per defensive action in 60% of the pitch", "StatsBomb/Wyscout PPDA (adaptation)"),
    Metric("regain_share", ("all",) + ZONES, "success", rc.HIGHER, "pressures", "regain", "one",
           "Share of pressures followed by an open-play ball win within 5 s", "StatsBomb Pressure Regains (adaptation)"),
    Metric("eng_final_third_after_pressure", PRESS_ZONES, "cost", rc.LOWER, "visits_pressed", "final_third", "one",
           "Share of opponent possessions pressured in the zone that reach the final third afterwards", "ours"),
    Metric("eng_shot_20s_after_pressure", PRESS_ZONES, "cost", rc.LOWER, "visits_pressed", "shot", "one",
           "Share of opponent possessions pressured in the zone with a shot within 20 live s, no restart", "Wyscout 20 s rule, transferred"),
    Metric("eng_npxg_20s_after_pressure", PRESS_ZONES, "cost", rc.LOWER, "visits_pressed", "np_xg", "one",
           "npxG of those shots per pressured possession", "StatsBomb xG, rule ours"),
    Metric("eng_forward_completion_pressed", ZONES, "success", rc.LOWER, "passes_forward", "completed", "one",
           "Completion of opponent forward passes under pressure starting in the zone", "StatsBomb under_pressure; split ours"),
    Metric("eng_long_share_pressed", ZONES, "success", rc.HIGHER, "passes_pressed", "long", "one",
           "Share of opponent pressured passes in the zone that are long", "Wyscout long pass"),
    Metric("eng_long_kept", ZONES, "success", rc.LOWER, "passes_long", "kept", "one",
           "Share of those long passes after which the opponent has the possession 5 s later", "ours"),
    Metric("recoveries_per100", ZONES, "success", rc.HIGHER, "recoveries", "per100", "faced",
           "In-play ball recoveries in the zone per 100 opponent possessions", "Wyscout recovery (adaptation)"),
    Metric("rec_final_third_15s", ZONES, "success", rc.HIGHER, "recoveries_outside_final", "final_third", "one",
           "Share of recoveries (starting before the final third) reaching it within 15 live s, no restart", "ours; 15 s is a convention"),
    Metric("rec_box_15s", ZONES, "success", rc.HIGHER, "recoveries", "box", "one",
           "Share of recoveries reaching the box within 15 live s, no restart", "ours; 15 s is a convention"),
    Metric("rec_positive_outcome", ZONES, "success", rc.HIGHER, "recoveries", "positive", "one",
           "Share of recovery possessions with a shot, attacking-half free kick or corner", "StatsBomb Positive Outcome (team transfer)"),
    Metric("rec_shot_20s", ZONES, "success", rc.HIGHER, "recoveries", "shot", "one",
           "Share of recoveries with a shot within 20 live s, no restart", "Wyscout loss-shot rule"),
    Metric("rec_npxg_20s", ZONES, "success", rc.HIGHER, "recoveries", "np_xg", "one",
           "npxG within 20 live s per recovery", "StatsBomb xG"),
)


def zone_of(x: float, high_x: float) -> str:
    if x >= high_x:
        return "high"
    return "middle" if x >= MIDDLE_START_X else "own"


def period_clock(events: list[dict]) -> dict[int, tuple[list[dict], dict[str, float], list[int]]]:
    out = {}
    for period in REGULAR_PERIODS:
        ordered = sorted((e for e in events if e["period"] == period), key=lambda e: e["index"])
        breaks = [e["index"] for e in ordered if break_of(e) is not None]
        out[period] = (ordered, live_elapsed(ordered, ordered[0]), breaks)
    return out


def shot_after(anchor: dict, team: str, clock: tuple[list[dict], dict[str, float], list[int]]) -> tuple[bool, float]:
    ordered, live, breaks = clock
    position = bisect_right(breaks, anchor["index"])
    limit = breaks[position] if position < len(breaks) else np.inf
    shots = [
        e
        for e in ordered
        if anchor["index"] < e["index"] < limit
        and e["type"]["name"] == "Shot"
        and e["team"]["name"] == team
        and live[e["id"]] - live[anchor["id"]] <= SHOT_SECONDS
    ]
    xg = sum(s["shot"]["statsbomb_xg"] for s in shots if s["shot"]["type"]["name"] != "Penalty")
    return bool(shots), xg


def visit_rows(
    part: dict, pressures: list[dict], won: set[str], keys: MatchKeys, defending: str, clock: tuple
) -> list[dict]:
    attacking = part["owner"]
    points = [(e, controlled_point(e)) for e in part["owner_events"]]
    reached = [e["index"] for e, p in points if p is not None and p[0] >= FINAL_THIRD_X]
    rows = []
    for variant, high_x in VARIANTS.items():
        for zone in PRESS_ZONES:
            inside = [p for p in pressures if zone_of(p["location"][0], high_x) == zone]
            if inside:
                anchor = inside[0]
            else:
                anchor = next(
                    (
                        e
                        for e in part["owner_events"]
                        if "location" in e and zone_of(PITCH_LENGTH - e["location"][0], high_x) == zone
                    ),
                    None,
                )
            if anchor is None:
                continue
            already = any(
                e["index"] < anchor["index"] and "location" in e and e["location"][0] >= FINAL_THIRD_X
                for e in part["owner_events"]
            )
            shot, xg = shot_after(anchor, attacking, clock)
            rows.append(
                {
                    **keys(defending, anchor),
                    "variant": variant,
                    "zone": zone,
                    "possession": part["possession"],
                    "pressed": bool(inside),
                    "beaten": bool(inside) and not any(p["id"] in won for p in inside),
                    "already_final": already,
                    "final_third": any(i > anchor["index"] for i in reached),
                    "shot": shot,
                    "np_xg": xg,
                }
            )
    return rows


def pressed_player(pressure: dict, by_id: dict[str, dict]) -> str | None:
    targets = aimed_players(pressure, by_id)
    for related in pressure.get("related_events", []):
        event = by_id.get(related)
        if event is not None and event.get("player", {}).get("id") in targets:
            return event["player"]["name"]
    return None


def build_tables() -> dict[str, pd.DataFrame]:
    teams = match_teams()
    stages = stage_of()
    names = ("receipts", "pressures", "passes", "ppda", "visits", "recoveries", "faced")
    rows: dict[str, list[dict]] = {name: [] for name in names}
    for match_id in all_match_ids():
        events = load_match(match_id)
        keys = MatchKeys(match_id, events, teams[match_id], stages[match_id])
        by_id = {e["id"]: e for e in events}
        challenges: dict[tuple[str, int], list[dict]] = {}
        for event in events:
            if is_challenge(event):
                challenges.setdefault((event["team"]["name"], event["period"]), []).append(event)
        regains = regain_flags(events, teams[match_id])
        clocks = period_clock(events)
        regular = [e for e in events if e["period"] in REGULAR_PERIODS and "team" in e]
        times = {
            period: ([timestamp_seconds(e) for e in data[0]], [e["possession_team"]["name"] for e in data[0]])
            for period, data in clocks.items()
        }
        pressures_by_part: dict[tuple[str, int, int], list[dict]] = {}
        won: set[str] = set()
        for position, event in enumerate(events):
            if event["period"] not in REGULAR_PERIODS or "team" not in event:
                continue
            acting = event["team"]["name"]
            other = keys.opponent_of[acting]
            kind = event["type"]["name"]
            if is_defensive_action(event) and event["location"][0] >= PITCH_LENGTH - OWN_60_PCT_X:
                rows["ppda"].append({**keys(acting, event), "actions": 1, "passes": 0})
            if kind == "Pass" and event["location"][0] <= OWN_60_PCT_X:
                rows["ppda"].append({**keys(other, event), "actions": 0, "passes": 1})
            if (
                kind == "Ball Receipt*"
                and "outcome" not in event.get("ball_receipt", {})
                and not db.is_set_piece_against(event, other)
            ):
                flags = receipt_flags(events, position, challenges, by_id, other)
                rows["receipts"].append(
                    {**keys(other, event), "x": PITCH_LENGTH - event["location"][0], "pressed": flags["pressed"]}
                )
            if kind == "Pass" and not is_restart_pass(event) and not db.is_set_piece_against(event, other):
                details = event["pass"]
                stamps, owners = times[event["period"]]
                later = bisect_right(stamps, timestamp_seconds(event) + KEEP_SECONDS) - 1
                rows["passes"].append(
                    {
                        **keys(other, event),
                        "x": PITCH_LENGTH - event["location"][0],
                        "pressed": bool(event.get("under_pressure")),
                        "completed": "outcome" not in details,
                        "forward": abs(details["angle"]) <= FORWARD_ANGLE,
                        "long": is_long_wyscout(details["length"], details.get("height", {}).get("name", "")),
                        "kept": owners[later] == acting,
                    }
                )
            if kind == "Pressure" and event["possession_team"]["name"] != acting:
                if db.is_set_piece_against(event, acting):
                    continue
                regain = regained(event, regains[acting], True)
                if regain:
                    won.add(event["id"])
                pressures_by_part.setdefault((acting, event["period"], event["possession"]), []).append(event)
                rows["pressures"].append(
                    {
                        **keys(acting, event),
                        "x": event["location"][0],
                        "regain": regain,
                        "pressed_player": pressed_player(event, by_id),
                    }
                )
        parts = match_parts(regular)
        for position, part in enumerate(parts):
            owner = part["owner"]
            defending = keys.opponent_of[owner]
            if part["play_pattern"] not in db.SET_PIECE_PATTERNS:
                rows["faced"].append(keys(defending, part["ordered"][0]))
                own_pressures = sorted(
                    pressures_by_part.get((defending, part["period"], part["possession"]), []),
                    key=lambda e: e["index"],
                )
                rows["visits"].extend(
                    visit_rows(part, own_pressures, won, keys, defending, clocks[part["period"]])
                )
            if position == 0:
                continue
            previous = parts[position - 1]
            if (
                previous["owner"] == owner
                or previous["period"] != part["period"]
                or previous["play_pattern"] in db.SET_PIECE_PATTERNS
                or part["play_pattern"] in (OTHER_PLAY_PATTERN, "From Kick Off")
                or not is_in_play_start(part)
                or is_ball_drop_loss(previous, part)
            ):
                continue
            following = parts[position + 1] if position + 1 < len(parts) else None
            if following is not None and following["period"] != part["period"]:
                following = None
            loss = loss_row(previous, part, following, clocks[part["period"]][0])
            rows["recoveries"].append(
                {
                    **keys(owner, part["first_owner"]),
                    "possession": part["possession"],
                    "x": loss["opp_start_x"],
                    "final_third": loss["opp_reach_final_third_15s"],
                    "box": loss["opp_reach_box_15s"],
                    "shot": loss["opp_shot_20s"],
                    "np_xg": loss["opp_np_xg_20s"],
                }
            )
    tables = {name: pd.DataFrame(value) for name, value in rows.items()}
    for table in tables.values():
        table["one"] = 1.0
    outcomes = rc.load_possessions(exclude_set_pieces=False)
    outcomes = outcomes[outcomes["owned"]][["match_id", "team", "period", "possession", "positive_outcome"]]
    recoveries = tables["recoveries"].merge(
        outcomes, on=["match_id", "team", "period", "possession"], how="left", validate="one_to_one"
    )
    recoveries["positive"] = recoveries["positive_outcome"].fillna(False).astype(float)
    recoveries["per100"] = 100.0
    tables["recoveries"] = recoveries
    return tables


def frame_for(tables: dict[str, pd.DataFrame], metric: Metric, zone: str, variant: str) -> pd.DataFrame:
    high_x = VARIANTS[variant]
    name = metric.frame
    if name == "ppda":
        return tables["ppda"]
    if name == "visits_pressed":
        data = tables["visits"]
        data = data[(data["variant"] == variant) & (data["zone"] == zone) & data["pressed"]]
        if metric.numerator == "final_third":
            data = data[~data["already_final"]]
        return data
    source = {"passes_forward": "passes", "passes_pressed": "passes", "passes_long": "passes", "recoveries_outside_final": "recoveries"}
    data = tables[source.get(name, name)]
    if name == "passes_forward":
        data = data[data["pressed"] & data["forward"]]
    elif name == "passes_pressed":
        data = data[data["pressed"]]
    elif name == "passes_long":
        data = data[data["pressed"] & data["long"]]
    elif name == "recoveries_outside_final":
        data = data[data["final_third"].notna()]
    if metric.name == "pressure_share":
        return data.assign(in_zone=[zone_of(x, high_x) == zone for x in data["x"]])
    if zone == "all":
        return data
    return data[np.array([zone_of(x, high_x) == zone for x in data["x"]], dtype=bool)]


def metric_rows(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    out = []
    for variant in VARIANTS:
        for metric in METRICS:
            for zone in metric.zones:
                if variant != MAIN and zone == "all":
                    continue
                data = frame_for(tables, metric, zone, variant)
                if metric.denominator == "faced":
                    index = rc.match_team_index()
                    num = data.groupby(["match_id", "team"])[metric.numerator].sum().reindex(index, fill_value=0.0)
                    den = tables["faced"].groupby(["match_id", "team"])["one"].sum().reindex(index, fill_value=0.0)
                    piece = pd.DataFrame({"numerator": num, "denominator": den}).reset_index()
                    piece["metric"] = f"{metric.name}_{zone}"
                    piece["direction"] = metric.direction
                else:
                    piece = rc.per_match(
                        data.astype({metric.numerator: float}),
                        f"{metric.name}_{zone}",
                        metric.numerator,
                        metric.direction,
                        metric.denominator,
                    )
                piece["variant"] = variant
                out.append(piece)
    return pd.concat(out, ignore_index=True)


def definitions_table() -> pd.DataFrame:
    rows = [
        {
            "metric": f"{m.name}_{zone}",
            "family": m.family,
            "zone": zone,
            "favourable_direction": "higher" if m.direction == rc.HIGHER else "lower",
            "definition": m.definition,
            "source": m.source,
        }
        for m in METRICS
        for zone in m.zones
    ]
    rows.append(
        {
            "metric": "zones",
            "family": "definition",
            "zone": "high | middle | own",
            "favourable_direction": "",
            "definition": f"Ball location in the defending team's view: high x >= {HIGH_X:.2f} yards (40 m from the goal attacked), middle 40 <= x < high, own x < 40. Sensitivity: high x >= 80 and x >= 60",
            "source": "Opta high turnover 40 m (read on a web.archive copy of 2025-10-28, checked 2026-12-21; the live page returns 403); thirds and sensitivity are conventions",
        }
    )
    return pd.DataFrame(rows)


def comparison_tables(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    comparisons, verdicts = [], []
    for variant in VARIANTS:
        data = rows[rows["variant"] == variant]
        comparison = rc.compare_rivals(data)
        comparison.insert(0, "variant", variant)
        verdict = rc.verdict(comparison, data)
        verdict.insert(0, "variant", variant)
        comparisons.append(comparison)
        verdicts.append(verdict)
    chance = []
    for variant in VARIANTS:
        data = rows[rows["variant"] == variant]
        block = rc.block_chance(data)
        block.insert(0, "variant", variant)
        chance.append(block)
    return pd.concat(comparisons, ignore_index=True), pd.concat(verdicts, ignore_index=True), pd.concat(chance, ignore_index=True)


def counts(tables: dict[str, pd.DataFrame], keep, variant: str, zone: str) -> dict:
    high_x = VARIANTS[variant]
    subset = {name: table[keep(table)] for name, table in tables.items()}
    in_zone = lambda data: data[np.array([zone_of(x, high_x) == zone for x in data["x"]], dtype=bool)]
    receipts, pressures, recoveries = (in_zone(subset[n]) for n in ("receipts", "pressures", "recoveries"))
    visits = subset["visits"]
    visits = visits[(visits["variant"] == variant) & (visits["zone"] == zone)]
    pressed, free = visits[visits["pressed"]], visits[~visits["pressed"]]
    beaten = pressed[pressed["beaten"]]
    faced = len(subset["faced"])
    share = lambda a, b: a / b if b else np.nan
    open_pressed, open_free, open_beaten = (d[~d["already_final"]] for d in (pressed, free, beaten))
    return {
        "variant": variant,
        "zone": zone,
        "england_possessions": faced,
        "receipts": len(receipts),
        "receipts_challenged": int(receipts["pressed"].sum()),
        "aggression": share(receipts["pressed"].sum(), len(receipts)),
        "pressures": len(pressures),
        "regains": int(pressures["regain"].sum()),
        "regain_share": share(pressures["regain"].sum(), len(pressures)),
        "recoveries": len(recoveries),
        "recoveries_per100": share(100 * len(recoveries), faced),
        "recovery_shots": int(recoveries["shot"].sum()),
        "recovery_np_xg": recoveries["np_xg"].sum(),
        "recovery_shots_per100": share(100 * recoveries["shot"].sum(), faced),
        "recovery_np_xg_per100": share(100 * recoveries["np_xg"].sum(), faced),
        "recovery_positive": int(recoveries["positive"].sum()),
        "pressured_possessions": len(pressed),
        "pressured_final_third_n": len(open_pressed),
        "pressured_final_third": int(open_pressed["final_third"].sum()),
        "pressured_final_third_share": share(open_pressed["final_third"].sum(), len(open_pressed)),
        "unpressed_possessions": len(free),
        "unpressed_final_third_n": len(open_free),
        "unpressed_final_third": int(open_free["final_third"].sum()),
        "unpressed_final_third_share": share(open_free["final_third"].sum(), len(open_free)),
        "cost_shots": int(pressed["shot"].sum()),
        "cost_shot_share": share(pressed["shot"].sum(), len(pressed)),
        "cost_np_xg": pressed["np_xg"].sum(),
        "cost_np_xg_per100_pressured": share(100 * pressed["np_xg"].sum(), len(pressed)),
        "unpressed_shots": int(free["shot"].sum()),
        "unpressed_np_xg": free["np_xg"].sum(),
        "beaten_possessions": len(beaten),
        "beaten_final_third_n": len(open_beaten),
        "beaten_final_third": int(open_beaten["final_third"].sum()),
        "beaten_shots": int(beaten["shot"].sum()),
        "beaten_np_xg": beaten["np_xg"].sum(),
    }


def rival_filter(names: tuple[str, ...], versus: bool):
    matches = {rc.RIVALS[r].match_id for r in names if r in rc.RIVALS}

    def keep(table: pd.DataFrame) -> pd.Series:
        mine = table["team"].isin(names)
        against = table["match_id"].isin(matches) & (table["opponent"] == TEAM)
        return mine & (against if versus else ~against)

    return keep


def scopes() -> list[tuple[str, object]]:
    every = rc.RIVAL_NAMES
    out: list[tuple[str, object]] = [(r, rival_filter((r,), True)) for r in every]
    out.append((POOLED, rival_filter(every, True)))
    out += [(f"pooled without {r}", rival_filter(tuple(x for x in every if x != r), True)) for r in every]
    out.append((OTHER_MATCHES, rival_filter(every, False)))
    england = [m for m, sides in match_teams().items() if TEAM in sides]
    out.append((FIELD, lambda t: (t["team"] != TEAM) & ~t["match_id"].isin(england)))
    return out


def zones_table(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"scope": scope, **counts(tables, keep, variant, zone)}
            for variant in VARIANTS
            for scope, keep in scopes()
            for zone in PRESS_ZONES
        ]
    )


def states_table(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    base = rival_filter(rc.RIVAL_NAMES, True)
    group_rivals = tuple(r for r, info in rc.RIVALS.items() if info.stage == "group")
    splits: list[tuple[str, str, object]] = [
        ("game_state", state, lambda t, s=state: base(t) & (t["game_state"] == s))
        for state in ("losing", "drawing", "winning")
    ]
    splits.append(("stage", "group", rival_filter(group_rivals, True)))
    splits.append(("stage", "knockout", rival_filter(tuple(r for r in rc.RIVAL_NAMES if r not in group_rivals), True)))
    out = []
    for split, value, keep in splits:
        for variant in VARIANTS:
            for zone in PRESS_ZONES:
                row = counts(tables, keep, variant, zone)
                out.append({"split": split, "value": value, **row})
    return pd.DataFrame(out)


def players_table(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    pressures = tables["pressures"]
    pressures = pressures[(pressures["opponent"] == TEAM) & pressures["team"].isin(rc.RIVAL_NAMES)]
    out = []
    for short in FOCUS_PLAYERS:
        mine = pressures[pressures["pressed_player"].fillna("").str.split().map(lambda words: short in words)]
        for scope, data in [(POOLED, mine)] + [(r, mine[mine["team"] == r]) for r in rc.RIVAL_NAMES]:
            for variant, high_x in VARIANTS.items():
                for zone in ZONES:
                    cell = data[np.array([zone_of(x, high_x) == zone for x in data["x"]], dtype=bool)]
                    out.append(
                        {
                            "player": short,
                            "scope": scope,
                            "variant": variant,
                            "zone": zone,
                            "times_pressed": len(cell),
                            "regains_5s": int(cell["regain"].sum()),
                            "regain_share": cell["regain"].mean() if len(cell) else np.nan,
                            "unmatched_rival_pressures": int(pressures["pressed_player"].isna().sum()),
                        }
                    )
    return pd.DataFrame(out)


def recount_zone(x: float) -> str | None:
    if x <= RECOUNT_HIGH_X:
        return "high"
    return "middle" if x <= RECOUNT_FINAL_X else None


def simple_recount_table() -> pd.DataFrame:
    totals = {(zone, pressed): [0, 0] for zone in PRESS_ZONES for pressed in (True, False)}
    for match_id, sides in match_teams().items():
        if TEAM not in sides or not any(side in rc.RIVALS for side in sides):
            continue
        possessions: dict[tuple[int, int], list[dict]] = {}
        for event in sorted(load_match(match_id), key=lambda e: e["index"]):
            if (
                event["period"] in REGULAR_PERIODS
                and event["possession_team"]["name"] == TEAM
                and event["play_pattern"]["name"] not in db.SET_PIECE_PATTERNS
                and "location" in event
            ):
                possessions.setdefault((event["period"], event["possession"]), []).append(event)
        for events in possessions.values():
            england = [e for e in events if e["team"]["name"] == TEAM and e["type"]["name"] in RECOUNT_EVENTS]
            for zone in PRESS_ZONES:
                inside = [e for e in england if recount_zone(e["location"][0]) == zone]
                if not inside:
                    continue
                pressure = next(
                    (
                        e
                        for e in events
                        if e["team"]["name"] != TEAM
                        and e["type"]["name"] == "Pressure"
                        and recount_zone(PITCH_LENGTH - e["location"][0]) == zone
                    ),
                    None,
                )
                anchor = pressure or inside[0]
                reached = any(e["index"] > anchor["index"] and e["location"][0] >= RECOUNT_FINAL_X for e in england)
                cell = totals[(zone, pressure is not None)]
                cell[0] += reached
                cell[1] += 1
    return pd.DataFrame(
        [
            {"zone": zone, "pressed": pressed, "possessions": n, "reaching_final_third": k, "share": k / n}
            for (zone, pressed), (k, n) in totals.items()
        ]
    )


def chart(zones: pd.DataFrame) -> None:
    main = zones[zones["variant"] == MAIN].set_index(["scope", "zone"])
    panels = (
        ("aggression", "receipts", "Frequency: receipts challenged within 2 s", "%", 100.0),
        ("regain_share", "pressures", "Success: ball won within 5 s of a pressure", "% of pressures", 100.0),
        ("recovery_shots_per100", "recovery_shots", "Success: shots within 20 s of a recovery", "shots per 100 England possessions", 1.0),
        ("cost_shot_share", "pressured_possessions", "Cost: England shot within 20 s of the pressure", "% of pressured possessions", 100.0),
    )
    series = ((POOLED, "7 rivals v England", "#1f77b4"), (OTHER_MATCHES, "same 7, other matches", "#bbbbbb"))
    figure, axes = plt.subplots(2, 2, figsize=(14, 10))
    for axis, (column, n_column, title, unit, scale) in zip(axes.flat, panels):
        for offset, (scope, label, colour) in enumerate(series):
            values = [main.loc[(scope, zone), column] * scale for zone in PRESS_ZONES]
            positions = np.arange(len(PRESS_ZONES)) + (offset - 0.5) * 0.26
            axis.bar(positions, values, width=0.24, color=colour, label=label)
            for x, value, zone in zip(positions, values, PRESS_ZONES):
                axis.text(x, value, f"{value:.1f}\n{'shots' if n_column == 'recovery_shots' else 'n'}={int(main.loc[(scope, zone), n_column])}", ha="center", va="bottom", fontsize=9)
        axis.set_xticks(range(len(PRESS_ZONES)), ["High (\u2264 40 m from goal)", "Middle (below that, down to own third)"])
        axis.set_title(title, fontsize=11)
        axis.set_ylabel(unit)
        axis.margins(y=0.2)
        axis.spines[["top", "right"]].set_visible(False)
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    figure.suptitle("Pressing England high or in the middle third: Euro 2024, regular time, corner and free-kick possessions excluded", fontsize=13)
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    figure.savefig(CHART_FILE, dpi=130)
    plt.close(figure)


def export() -> None:
    definitions_table().to_csv(DEFINITIONS_FILE, index=False)
    tables = build_tables()
    rows = metric_rows(tables)
    comparison, verdict, chance = comparison_tables(rows)
    comparison.to_csv(COMPARISON_FILE, index=False)
    verdict.to_csv(VERDICT_FILE, index=False)
    chance.to_csv(CHANCE_FILE, index=False)
    zones = zones_table(tables)
    zones.to_csv(ZONES_FILE, index=False)
    states_table(tables).to_csv(STATES_FILE, index=False)
    players_table(tables).to_csv(PLAYERS_FILE, index=False)
    chart(zones)
    simple_recount_table().to_csv(RECOUNT_FILE, index=False)


if __name__ == "__main__":
    export()
