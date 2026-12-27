from collections import Counter
from dataclasses import dataclass

import pandas as pd

import players_connections
import players_defending
import players_pressure_target
import players_threat
from build_up import FINAL_THIRD_X, PROCESSED_DIR, timestamp_seconds
from download_data import england_match_ids
from england_positions import (
    POSITION_ABBREVIATIONS,
    TEAM,
    actions_of,
    formation_label,
    load_events,
    phase_actions,
    player_positions,
    surname,
    tag_actions,
)
from final_third_attack import FOOT_PARTS
from final_third_attack_360 import is_open_play_pass
from match_timeline import build_changes, match_info, state_of
from players_common import (
    CORE_MINUTES,
    EXTRA_TIME_PERIODS,
    REGULAR_PERIODS,
    Match,
    evaluate_metric,
    load_matches,
    metric_table,
    per_match_ratio,
    period_ends,
    player_minutes,
)

PREFIX = "lineup"
GROUP_STAGE_NAME = "Group Stage"
FINAL_STAGE_NAME = "Final"
XI_SIZE = 11
MAIN_SHAPE = "4-2-3-1"
REPORT_SHAPES = (MAIN_SHAPE, "3-4-2-1")
HALF_TIME_CLOCK = 45.0
HALF_TIME_LABEL = "HT"
LEFT_SIDE_SLOTS = ("LB", "LWB")
CROSS_POSITIONS = ("Left Back", "Left Wing Back")
SLOT_ORDER = list(POSITION_ABBREVIATIONS.values())
PHASE_NAMES = {"in": "open-play passes and completed receipts", "out": "defensive actions"}
FOOT_DEFINITION = "Open-play passes with the player's most used foot / his open-play passes with either foot"
FOOT_SOURCE = "StatsBomb body_part; share is own"
FOOT_EXCLUSIONS = "Pass types Throw-in, Free Kick, Corner, Goal Kick, Kick Off; other body parts; extra time"
CROSS_DEFINITION = "Crosses / open-play passes with either foot, started at x>=80 while at left back or left wing-back"


@dataclass(frozen=True)
class FormationSpell:
    match_id: int
    period: int
    start: float
    end: float
    formation: str


@dataclass(frozen=True)
class Role:
    player: str
    metric: str
    role: str
    main: bool = True


ROLES = (
    Role("Jordan Pickford", "own_third_pass_share", "Plays many of the team's passes in their own third"),
    Role("Kyle Walker", "shot_involvement_share", "Takes no part in the shots"),
    Role("Kyle Walker", "deep_progression_share", "Brings the ball into the final third", False),
    Role("John Stones", "pressured_pass_completion", "Completes his passes under pressure"),
    Role("Marc Guehi", "dominant_foot_share", "Uses both feet"),
    Role("Luke Shaw", "dominant_foot_share", "Left-footed left back; too few minutes to describe a role"),
    Role("Kieran Trippier", "dominant_foot_share", "Left back who plays with his right foot"),
    Role("Kieran Trippier", "left_side_cross_share", "Rarely crosses", False),
    Role("Declan Rice", "between_lines_receipt_rate", "Receives in front of the block, not between the lines"),
    Role("Kobbie Mainoo", "progressive_pass_share", "Does not move the ball forward with his passing"),
    Role("Bukayo Saka", "progressive_pass_share", "Moves the ball forward with his passing"),
    Role("Bukayo Saka", "box_entry_share", "Takes the ball into the box", False),
    Role("Jude Bellingham", "pressure_share", "Presses the most of the regular starters"),
    Role("Phil Foden", "box_entry_share", "Does not take the ball into the box"),
    Role("Phil Foden", "between_lines_receipt_share", "Receives between the lines", False),
    Role("Harry Kane", "progressive_receipt_share", "Receives few progressive passes"),
)


def england_matches(matches: list[Match]) -> list[Match]:
    ids = set(england_match_ids())
    selected = [m for m in matches if m.match_id in ids]
    return sorted(selected, key=lambda m: match_info(m.match_id)["match_date"])


def slot_of(position: str) -> str:
    return POSITION_ABBREVIATIONS[position]


def starting_event(match: Match, own: bool) -> dict:
    return next(
        e for e in match.events if e["type"]["name"] == "Starting XI" and (e["team"]["name"] == TEAM) == own
    )


def starting_elevens(matches: list[Match]) -> pd.DataFrame:
    rows = []
    for match in matches:
        info = match_info(match.match_id)
        tactics = starting_event(match, True)["tactics"]
        opponent_shape = formation_label(str(starting_event(match, False)["tactics"]["formation"]))
        rows.extend(
            {
                **info,
                "formation": formation_label(str(tactics["formation"])),
                "opponent_formation": opponent_shape,
                "slot": slot_of(entry["position"]["name"]),
                "position": entry["position"]["name"],
                "player": surname(entry["player"]["name"]),
                "player_full": entry["player"]["name"],
            }
            for entry in tactics["lineup"]
        )
    frame = pd.DataFrame(rows)
    order = frame["slot"].map(SLOT_ORDER.index)
    return frame.assign(order=order).sort_values(["match_date", "order"]).drop(columns="order").reset_index(drop=True)


def formation_spells(match: Match) -> list[FormationSpell]:
    ends = {period: seconds for period, (_, seconds) in period_ends(match.events).items()}
    shifts = [
        e for e in match.events if e["team"]["name"] == TEAM and e["type"]["name"] in ("Starting XI", "Tactical Shift")
    ]
    spells = []
    active = formation_label(str(shifts[0]["tactics"]["formation"]))
    for period, end in ends.items():
        start = 0.0
        for event in (e for e in shifts if e["period"] == period):
            now = timestamp_seconds(event)
            spells.append(FormationSpell(match.match_id, period, start, now, active))
            start, active = now, formation_label(str(event["tactics"]["formation"]))
        spells.append(FormationSpell(match.match_id, period, start, end, active))
    return [s for s in spells if s.end > s.start]


def stint_table(matches: list[Match]) -> pd.DataFrame:
    rows = []
    for match in matches:
        info = match_info(match.match_id)
        spells = formation_spells(match)
        for interval in (i for i in match.intervals if i.team == TEAM):
            for spell in (s for s in spells if s.period == interval.period):
                seconds = min(interval.end_seconds, spell.end) - max(interval.start_seconds, spell.start)
                if seconds <= 0:
                    continue
                rows.append(
                    {
                        **info,
                        "period": interval.period,
                        "formation": spell.formation,
                        "slot": slot_of(interval.position),
                        "player": surname(interval.player),
                        "player_full": interval.player,
                        "minutes": seconds / 60,
                    }
                )
    return pd.DataFrame(rows)


def minutes_by(stints: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    regular = stints["period"].isin(REGULAR_PERIODS)
    knockout = stints["stage"] != GROUP_STAGE_NAME
    split = stints.assign(
        minutes_regular=stints["minutes"].where(regular, 0.0),
        minutes_extra_time=stints["minutes"].where(~regular, 0.0),
        minutes_knockout_regular=stints["minutes"].where(knockout & regular, 0.0),
        minutes_knockout=stints["minutes"].where(knockout, 0.0),
    )
    return split.groupby(keys, as_index=False).agg(
        matches=("match_id", "nunique"),
        minutes=("minutes", "sum"),
        minutes_regular=("minutes_regular", "sum"),
        minutes_extra_time=("minutes_extra_time", "sum"),
        minutes_knockout=("minutes_knockout", "sum"),
        minutes_knockout_regular=("minutes_knockout_regular", "sum"),
    )


def player_table(stints: pd.DataFrame, starters: pd.DataFrame, changes: pd.DataFrame) -> pd.DataFrame:
    table = minutes_by(stints, ["player", "player_full"])
    counts = {
        "starts": starters["player"].value_counts(),
        "knockout_starts": starters.loc[starters["stage"] != GROUP_STAGE_NAME, "player"].value_counts(),
        "times_on": changes["player_on"].value_counts(),
        "times_off": changes["player_off"].value_counts(),
    }
    for name, values in counts.items():
        table[name] = table["player"].map(values).fillna(0).astype(int)
    slots = starters.groupby("player")["slot"].agg(lambda s: "; ".join(f"{k} {v}" for k, v in s.value_counts().items()))
    table["starting_slots"] = table["player"].map(slots)
    return table.sort_values(["minutes", "starts"], ascending=False).reset_index(drop=True)


def position_table(stints: pd.DataFrame) -> pd.DataFrame:
    table = minutes_by(stints, ["formation", "slot", "player"])
    return table.sort_values(["formation", "slot", "minutes"], ascending=[True, True, False]).reset_index(drop=True)


def formation_table(matches: list[Match], starters: pd.DataFrame) -> pd.DataFrame:
    spells = pd.DataFrame(
        {**match_info(s.match_id), "period": s.period, "formation": s.formation, "minutes": (s.end - s.start) / 60}
        for match in matches
        for s in formation_spells(match)
    )
    table = minutes_by(spells, ["formation"])
    starts = starters.drop_duplicates("match_id")["formation"].value_counts()
    table.insert(1, "starts", table["formation"].map(starts).fillna(0).astype(int))
    return table.sort_values("minutes", ascending=False).reset_index(drop=True)


def clock_text(clock_minute: float) -> str:
    seconds = round(clock_minute * 60)
    return f"{seconds // 60}:{seconds % 60:02d}"


def with_moments(changes: pd.DataFrame) -> pd.DataFrame:
    half_time = (changes["period"] == 2) & (changes["clock_minute"] <= HALF_TIME_CLOCK)
    goals = changes["england_goal_diff"]
    return changes.assign(
        clock=changes["clock_minute"].map(clock_text),
        match_minute=changes["tv_label"].where(~half_time, HALF_TIME_LABEL),
        elapsed_minutes=changes["minute"],
        half_time=half_time,
        extra_time=changes["period"].isin(EXTRA_TIME_PERIODS),
        state=goals.map(state_of),
    )


def running_scores(matches: list[Match]) -> pd.DataFrame:
    rows = []
    for match in matches:
        score = [0, 0]
        for event in match.events:
            kind = event["type"]["name"]
            if event["team"]["name"] == TEAM and kind in ("Substitution", "Tactical Shift"):
                rows.append({"match_id": match.match_id, "score": f"{score[0]}-{score[1]}"})
            if kind == "Own Goal For" or (kind == "Shot" and event["shot"]["outcome"]["name"] == "Goal"):
                score[0 if event["team"]["name"] == TEAM else 1] += 1
    return pd.DataFrame(rows)


def all_changes(matches: list[Match]) -> pd.DataFrame:
    changes = with_moments(build_changes([m.match_id for m in matches]))
    scores = running_scores(matches)
    if list(scores["match_id"]) != list(changes["match_id"]):
        raise ValueError("Changes and running scores are not in the same order")
    gaps = scores["score"].map(lambda s: int(s.split("-")[0]) - int(s.split("-")[1]))
    if not (gaps.to_numpy() == changes["england_goal_diff"].to_numpy()).all():
        raise ValueError("Running score differs from the timeline goal difference")
    return changes.assign(score=scores["score"].to_numpy())


def main_slot(stints: pd.DataFrame, match_id: int, player: str) -> tuple[str, float]:
    own = stints[(stints["match_id"] == match_id) & (stints["player"] == player)]
    by_slot = own.groupby("slot")["minutes"].sum()
    return str(by_slot.idxmax()), float(by_slot.sum())


def slots_left(match: Match) -> dict[str, str]:
    last: dict[str, tuple[int, float, str]] = {}
    for interval in (i for i in match.intervals if i.team == TEAM):
        key = (interval.period, interval.end_seconds, slot_of(interval.position))
        last[surname(interval.player)] = max(last.get(surname(interval.player), key), key)
    return {player: slot for player, (_, _, slot) in last.items()}


def substitution_table(matches: list[Match], changes: pd.DataFrame, stints: pd.DataFrame) -> pd.DataFrame:
    subs = changes[changes["kind"] == "substitution"].copy()
    left = {m.match_id: slots_left(m) for m in matches}
    entered = [main_slot(stints, row.match_id, row.player_on) for row in subs.itertuples()]
    subs["slot_off"] = [left[row.match_id][row.player_off] for row in subs.itertuples()]
    subs["slot_on"] = [slot for slot, _ in entered]
    subs["minutes_on"] = [minutes for _, minutes in entered]
    columns = [
        "match_id", "match_date", "opponent", "stage", "period", "extra_time", "half_time", "match_minute", "clock",
        "elapsed_minutes", "player_off", "slot_off", "player_on", "slot_on", "minutes_on", "score",
        "england_goal_diff", "state", "reason", "formation_before",
    ]
    return subs[columns].rename(columns={"formation_before": "formation"}).reset_index(drop=True)


def shape_change_table(changes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in changes[changes["kind"] == "formation_change"].itertuples():
        earlier = changes[
            (changes["match_id"] == row.match_id)
            & (changes["period"] == row.period)
            & (changes["kind"] == "substitution")
            & (changes["clock_minute"] <= row.clock_minute)
        ]
        latest = earlier[earlier["clock_minute"] == earlier["clock_minute"].max()]
        rows.append(
            {
                "match_id": row.match_id,
                "match_date": row.match_date,
                "opponent": row.opponent,
                "stage": row.stage,
                "period": row.period,
                "extra_time": row.extra_time,
                "match_minute": row.match_minute,
                "clock": row.clock,
                "elapsed_minutes": row.elapsed_minutes,
                "formation_before": row.formation_before,
                "formation_after": row.formation_after,
                "score": row.score,
                "england_goal_diff": row.england_goal_diff,
                "state": row.state,
                "last_substitutions": "; ".join(f"{s.player_on} for {s.player_off}" for s in latest.itertuples()) or None,
                "seconds_after_substitution": round((row.clock_minute - latest["clock_minute"].max()) * 60)
                if len(latest)
                else None,
            }
        )
    return pd.DataFrame(rows).astype({"seconds_after_substitution": "Int64"})


def entries_by_state(subs: pd.DataFrame) -> pd.DataFrame:
    table = subs.groupby(["state", "player_on"], as_index=False).agg(
        times_on=("match_id", "size"),
        matches=("match_id", "nunique"),
        opponents=("opponent", "; ".join),
        match_minutes=("match_minute", "; ".join),
    )
    table["matches_with_substitutions"] = table["state"].map(subs.groupby("state")["match_id"].nunique())
    table["substitutions"] = table["state"].map(subs["state"].value_counts())
    return table.sort_values(["state", "times_on"], ascending=[True, False]).reset_index(drop=True)


def largest(table: pd.DataFrame, columns: list[str]) -> set[str]:
    return set(table.sort_values(columns, ascending=False)["player"].head(XI_SIZE))


def probable_eleven(starters: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    final = starters[starters["stage"] == FINAL_STAGE_NAME]
    by_starts = largest(players, ["starts", "minutes"])
    by_knockout = largest(players, ["minutes_knockout"])
    fixed = set(final["player"]) & by_starts & by_knockout
    others = (by_starts | by_knockout) - set(final["player"])
    main_shape = starters[starters["formation"] == MAIN_SHAPE]
    rows = []
    for row in final.itertuples():
        own = main_shape[main_shape["player"] == row.player]
        elsewhere = own.loc[own["slot"] != row.slot, "slot"].value_counts()
        in_slot = main_shape[(main_shape["slot"] == row.slot) & main_shape["player"].isin(others)]
        rows.append(
            {
                "formation": row.formation,
                "slot": row.slot,
                "player": row.player,
                "status": "fixed" if row.player in fixed else "doubt",
                "alternative": None if row.player in fixed else "; ".join(sorted(in_slot["player"].unique())),
                "in_most_starts_eleven": row.player in by_starts,
                "in_most_knockout_minutes_eleven": row.player in by_knockout,
                "main_shape_starts_in_slot": int((own["slot"] == row.slot).sum()),
                "main_shape_starts_elsewhere": "; ".join(f"{slot} {n}" for slot, n in elsewhere.items()) or None,
            }
        )
    columns = ["player", "starts", "matches", "minutes", "minutes_regular", "minutes_knockout", "minutes_knockout_regular"]
    return pd.DataFrame(rows).merge(players[columns], on="player", how="left")


def doubt_table(
    probable: pd.DataFrame, starters: pd.DataFrame, players: pd.DataFrame, stints: pd.DataFrame, locations: pd.DataFrame
) -> pd.DataFrame:
    rows = []
    for doubt in probable[probable["status"] == "doubt"].itertuples():
        for player in (doubt.player, *doubt.alternative.split("; ")):
            total = players[players["player"] == player].iloc[0]
            own = stints[stints["player"] == player]
            left = own[own["slot"].isin(LEFT_SIDE_SLOTS)]
            slot_minutes = own[(own["formation"] == MAIN_SHAPE) & (own["slot"] == doubt.slot)]
            touched = locations[
                (locations["formation"] == MAIN_SHAPE) & (locations["slot"] == doubt.slot) & (locations["player"] == player)
            ].set_index("phase")["n_actions"]
            started = starters[starters["player"] == player]
            rows.append(
                {
                    "slot": doubt.slot,
                    "player": player,
                    "started_final": bool((started["stage"] == FINAL_STAGE_NAME).any()),
                    "starts": int(total["starts"]),
                    "starts_in_slot": int((started["slot"] == doubt.slot).sum()),
                    "minutes": total["minutes"],
                    "minutes_regular": total["minutes_regular"],
                    "minutes_knockout": total["minutes_knockout"],
                    "minutes_knockout_regular": total["minutes_knockout_regular"],
                    "left_side_minutes_knockout": left.loc[left["stage"] != GROUP_STAGE_NAME, "minutes"].sum(),
                    "main_shape_slot_minutes": slot_minutes["minutes"].sum(),
                    "main_shape_slot_minutes_knockout": slot_minutes.loc[
                        slot_minutes["stage"] != GROUP_STAGE_NAME, "minutes"
                    ].sum(),
                    "slot_actions_with_ball": int(touched.get("in", 0)),
                    "slot_actions_without_ball": int(touched.get("out", 0)),
                    "enough_minutes_to_compare": bool(round(total["minutes_regular"]) >= CORE_MINUTES),
                }
            )
    return pd.DataFrame(rows)


def excluded_from_locations(event: dict) -> bool:
    if event["type"]["name"] == "Pass":
        return not is_open_play_pass(event)
    return "outcome" in event.get("ball_receipt", {})


def shape_actions(matches: list[Match]) -> list[tuple[str, str, str, pd.DataFrame]]:
    actions = []
    for match in matches:
        dropped = {e["index"] for e in match.events if excluded_from_locations(e)}
        table = actions_of(tag_actions(load_events(match.match_id))).assign(match_id=match.match_id)
        actions.append(table[~table["index"].isin(dropped)])
    together = pd.concat(actions, ignore_index=True)
    shapes = together["active_formation"].map(formation_label)
    return [
        (formation, phase, content, phase_actions(together[shapes == formation], phase))
        for formation in REPORT_SHAPES
        for phase, content in PHASE_NAMES.items()
    ]


def location_table(selections: list[tuple[str, str, str, pd.DataFrame]]) -> pd.DataFrame:
    frames = []
    for formation, phase, content, actions in selections:
        table = player_positions(actions)
        slot_total = table.groupby("slot")["n"].transform("sum")
        frames.append(
            table.assign(formation=formation, phase=phase, content=content, share_of_slot_actions=table["n"] / slot_total)
        )
    frame = pd.concat(frames, ignore_index=True)
    frame = frame.assign(player=frame["label"]).rename(columns={"n": "n_actions"})
    columns = ["formation", "phase", "content", "slot", "player", "x", "y", "n_actions", "share_of_slot_actions"]
    return frame[columns].sort_values(["formation", "phase", "slot", "n_actions"], ascending=[True, True, True, False])


def slot_location_table(selections: list[tuple[str, str, str, pd.DataFrame]]) -> pd.DataFrame:
    rows = []
    for formation, phase, content, actions in selections:
        for slot, group in actions.groupby("slot"):
            by_player = group["player"].map(surname).value_counts()
            rows.append(
                {
                    "formation": formation,
                    "phase": phase,
                    "content": content,
                    "slot": slot,
                    "x": group["x"].mean(),
                    "y": group["y"].mean(),
                    "n_actions": len(group),
                    "n_matches": group["match_id"].nunique(),
                    "main_player": by_player.index[0],
                    "main_player_actions": int(by_player.iloc[0]),
                    "players": "; ".join(f"{player} {count}" for player, count in by_player.items()),
                }
            )
    return pd.DataFrame(rows).sort_values(["formation", "phase", "slot"]).reset_index(drop=True)


def foot_of(event: dict) -> str | None:
    if event["type"]["name"] != "Pass" or not is_open_play_pass(event):
        return None
    part = event["pass"].get("body_part", {}).get("name")
    return part if part in FOOT_PARTS else None


def dominant_feet(matches: list[Match]) -> dict[tuple[str, str], str]:
    counts: dict[tuple[str, str], Counter[str]] = {}
    for match in matches:
        for event in match.events:
            foot = foot_of(event)
            if foot is not None and event["period"] in REGULAR_PERIODS:
                counts.setdefault((event["team"]["name"], event["player"]["name"]), Counter())[foot] += 1
    return {key: feet.most_common(1)[0][0] for key, feet in counts.items()}


def is_left_side_final_third_pass(event: dict) -> bool:
    return (
        foot_of(event) is not None
        and event["position"]["name"] in CROSS_POSITIONS
        and event["location"][0] >= FINAL_THIRD_X
    )


def is_left_side_cross(event: dict) -> bool:
    return is_left_side_final_third_pass(event) and bool(event["pass"].get("cross"))


@dataclass(frozen=True)
class RoleMetric:
    kind: str
    per_match: pd.DataFrame
    definition: str
    source: str
    exclusions: str


def definition_lookup() -> dict[str, tuple[str, str, str]]:
    tables = (
        players_connections.definitions_table(),
        players_threat.definitions_table(),
        players_pressure_target.definitions(),
    )
    known = {r.metric: (r.definition, r.source, r.exclusions) for t in tables for r in t.itertuples()}
    known |= {m.name: (m.definition, m.source, m.exclusions) for m in players_defending.METRICS}
    known["dominant_foot_share"] = (FOOT_DEFINITION, FOOT_SOURCE, FOOT_EXCLUSIONS)
    known["left_side_cross_share"] = (CROSS_DEFINITION, "StatsBomb pass.cross; share is own", FOOT_EXCLUSIONS)
    return known


def role_metrics(matches: list[Match], feet: dict[tuple[str, str], str]) -> dict[str, RoleMetric]:
    def with_dominant_foot(event: dict) -> bool:
        foot = foot_of(event)
        return foot is not None and foot == feet.get((event["team"]["name"], event["player"]["name"]))

    needed = {r.metric for r in ROLES}
    tables: dict[str, tuple[str, pd.DataFrame]] = {}
    for metric in players_connections.metrics_of(players_connections.receipt_index(matches)):
        if metric.name in needed:
            tables[metric.name] = (metric.kind, metric.build(matches, REGULAR_PERIODS))
    for spec in players_threat.metric_specs(players_threat.Lookups(matches)):
        if spec[0] in needed:
            tables[spec[0]] = (spec[1], players_threat.build_per_match(matches, spec))
    for metric in players_pressure_target.METRICS:
        if metric.name in needed:
            tables[metric.name] = (metric.kind, players_pressure_target.ratio(matches, metric))
    for metric in players_defending.METRICS:
        if metric.name in needed:
            own = metric.kind == "rate"
            tables[metric.name] = (metric.kind, per_match_ratio(matches, metric.numerator, metric.denominator, own))
    tables["dominant_foot_share"] = (
        "rate",
        per_match_ratio(matches, with_dominant_foot, lambda e: foot_of(e) is not None, True),
    )
    tables["left_side_cross_share"] = (
        "rate",
        per_match_ratio(matches, is_left_side_cross, is_left_side_final_third_pass, True),
    )
    known = definition_lookup()
    return {name: RoleMetric(kind, table, *known[name]) for name, (kind, table) in tables.items()}


def role_table(matches: list[Match], probable: pd.DataFrame) -> pd.DataFrame:
    minutes = player_minutes(matches)
    feet = dominant_feet(matches)
    metrics = role_metrics(matches, feet)
    judged = {
        name: evaluate_metric(m.per_match, minutes, PREFIX, name, m.kind).set_index("player") for name, m in metrics.items()
    }
    pooled = {name: metric_table(m.per_match, minutes) for name, m in metrics.items()}
    chosen = probable.set_index("player")
    alternatives = {a: s for a, s in zip(probable["alternative"], probable["slot"]) if a}
    rows = []
    for role in ROLES:
        name = surname(role.player)
        metric = metrics[role.metric]
        table = pooled[role.metric]
        own = table[(table["team"] == TEAM) & (table["player"] == role.player)].iloc[0]
        row = {
            "slot": chosen["slot"].get(name, alternatives.get(name)),
            "player": name,
            "status": chosen["status"].get(name, "alternative"),
            "main_role": role.main,
            "role": role.role,
            "metric": role.metric,
            "numerator": int(own["numerator"]),
            "denominator": int(own["denominator"]),
            "value_pct": 100 * own["value"],
            "definition": metric.definition,
            "definition_source": metric.source,
            "exclusions": metric.exclusions,
            "dominant_foot": feet[(TEAM, role.player)],
            "minutes_regular": own["minutes_regular"],
            "enough_minutes_to_compare": role.player in judged[role.metric].index,
        }
        if row["enough_minutes_to_compare"] and role.metric != "left_side_cross_share":
            peer = judged[role.metric].loc[role.player]
            row |= {
                "peer_group": peer["group"],
                "peer_median_pct": 100 * peer["median"],
                "rank": peer["rank"],
                "ranked_players": peer["total"],
                "matches_same_side": peer["matches_same_side"],
                "matches": peer["matches"],
                "outside_middle_half": peer["standout_main"],
            }
        rows.append(row)
    frame = pd.DataFrame(rows).convert_dtypes()
    order = frame["slot"].map(SLOT_ORDER.index)
    return frame.assign(order=order).sort_values(["order", "status"], kind="stable").drop(columns="order").reset_index(drop=True)


def build() -> dict[str, pd.DataFrame]:
    every = load_matches()
    matches = england_matches(every)
    starters = starting_elevens(matches)
    stints = stint_table(matches)
    changes = all_changes(matches)
    subs = substitution_table(matches, changes, stints)
    players = player_table(stints, starters, subs)
    selections = shape_actions(matches)
    locations = location_table(selections)
    probable = probable_eleven(starters, players)
    roles = role_table(every, probable)
    return {
        "starting_xi": starters,
        "player_minutes": players,
        "position_minutes": position_table(stints),
        "match_minutes": minutes_by(stints, ["match_date", "opponent", "stage", "player", "slot"])[
            ["match_date", "opponent", "stage", "player", "slot", "minutes", "minutes_regular", "minutes_extra_time"]
        ],
        "formations": formation_table(matches, starters),
        "substitutions": subs,
        "substitutions_by_state": entries_by_state(subs),
        "shape_changes": shape_change_table(changes),
        "probable_xi": probable,
        "doubt": doubt_table(probable, starters, players, stints, locations),
        "player_locations": locations,
        "slot_locations": slot_location_table(selections),
        "roles": roles[roles["main_role"]].drop(columns="main_role"),
        "roles_secondary": roles[~roles["main_role"]].drop(columns="main_role"),
    }


def export() -> dict[str, pd.DataFrame]:
    tables = build()
    for name, table in tables.items():
        table.round(3).to_csv(PROCESSED_DIR / f"{PREFIX}_{name}.csv", index=False)
    return tables


if __name__ == "__main__":
    for title, frame in export().items():
        print(f"{PREFIX}_{title}.csv: {len(frame)} rows")
