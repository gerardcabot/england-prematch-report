import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

import players_common as pc
from attacking_transition import OTHER_PLAY_PATTERN
from build_up import PROCESSED_DIR, lane_of, load_frames, match_teams, third_of, timestamp_seconds
from central_circulation_360 import disc_points, visible_share
from defensive_block import SET_PIECE_PATTERNS, is_offensive_foul, is_tackle
from defensive_pressing import regain_flags, regained
from england_positions import TEAM
from final_third_attack_360 import frame_has_valid_perspective
from match_timeline import goal_diff_before, goal_events, state_of

BLOCK = "defending"
PREFIX = f"players_{BLOCK}"
EXCLUDED_PATTERNS = SET_PIECE_PATTERNS | {OTHER_PLAY_PATTERN}
COVER_RADIUS = 10.0
VISIBLE_CUT = 0.9
PITCH_LENGTH = 120.0
PITCH_WIDTH = 80.0
STATE_LABELS = {"winning": "leading", "drawing": "level", "losing": "trailing"}
STAGE_BUCKETS = ("group", "knockout")
CONTEXT_KINDS = ("dribbled_past", "foul", "aerial_lost")

STATSBOMB_DOCS = "StatsBomb Open Data Events v4.0.0, https://github.com/hudl/open-data/tree/master/doc"
GLOSSARY = (
    "https://support.hudl.com/s/article/event-data-glossary-player-metrics?language=en_US&topic=Statsbomb_Global_Football_Data_Glossary"
)
REGAIN_ARTICLE = "https://support.hudl.com/s/article/pressure-regains?language=en_US&topic=Statsbomb_Global_Football_Data_Glossary"
RECOVERY_ARTICLE = "https://support.hudl.com/s/article/ball-recoveries?language=en_US&topic=Statsbomb_Global_Football_Data_Glossary"


def is_open_play(event: dict) -> bool:
    return event["play_pattern"]["name"] not in EXCLUDED_PATTERNS


def is_kind(event: dict, kind: str) -> bool:
    return event["type"]["name"] == kind and is_open_play(event)


def is_pressure(event: dict) -> bool:
    return is_kind(event, "Pressure")


def is_counterpressure(event: dict) -> bool:
    return is_pressure(event) and bool(event.get("counterpress"))


def is_defending_pressure(event: dict) -> bool:
    return is_pressure(event) and event["possession_team"]["name"] != event["team"]["name"]


def is_open_tackle(event: dict) -> bool:
    return is_tackle(event) and is_open_play(event)


def is_dribbled_past(event: dict) -> bool:
    return is_kind(event, "Dribbled Past")


def is_tackle_or_dribbled_past(event: dict) -> bool:
    return is_open_tackle(event) or is_dribbled_past(event)


def is_aerial_won(event: dict) -> bool:
    kind = event["type"]["name"]
    field = {"Pass": "pass", "Clearance": "clearance", "Shot": "shot", "Miscontrol": "miscontrol"}.get(kind)
    return field is not None and is_open_play(event) and bool(event.get(field, {}).get("aerial_won"))


def is_aerial_lost(event: dict) -> bool:
    return is_kind(event, "Duel") and event["duel"].get("type", {}).get("name") == "Aerial Lost"


def is_aerial(event: dict) -> bool:
    return is_aerial_won(event) or is_aerial_lost(event)


def is_foul(event: dict) -> bool:
    return is_kind(event, "Foul Committed") and not is_offensive_foul(event)


def is_foul_out_of_possession(event: dict) -> bool:
    return is_foul(event) and event["possession_team"]["name"] != event["team"]["name"]


def pass_type(event: dict) -> str | None:
    return event["pass"].get("type", {}).get("name") if event["type"]["name"] == "Pass" else None


def is_ball_recovery(event: dict) -> bool:
    if not is_open_play(event):
        return False
    if event["type"]["name"] == "Ball Recovery":
        return not event.get("ball_recovery", {}).get("recovery_failure")
    return pass_type(event) == "Recovery"


def is_interception(event: dict) -> bool:
    return is_open_play(event) and (event["type"]["name"] == "Interception" or pass_type(event) == "Interception")


@dataclass(frozen=True)
class Metric:
    name: str
    kind: str
    numerator: pc.EventFlag
    denominator: pc.EventFlag
    definition: str
    source: str
    reference: str
    exclusions: str


OPEN_PLAY_TEXT = "play_pattern From Corner, From Free Kick and Other excluded"
SHARE_TEXT = " / same team events while the player is on the pitch"

METRICS = (
    Metric("pressure_share", "share", is_pressure, is_pressure, "Pressure events" + SHARE_TEXT, "StatsBomb (share form: own)", GLOSSARY, OPEN_PLAY_TEXT),
    Metric(
        "pressure_regain_rate",
        "rate",
        is_defending_pressure,
        is_defending_pressure,
        "Own pressures followed by an in-play team regain within 5 s / own pressures. Adaptation of StatsBomb Pressure Regains",
        "StatsBomb, adaptation",
        REGAIN_ARTICLE,
        OPEN_PLAY_TEXT + "; pressures with own team as possession_team excluded; regains starting From Kick Off, Other or a restart excluded",
    ),
    Metric("counterpressure_share", "share", is_counterpressure, is_counterpressure, "Pressure events flagged counterpress" + SHARE_TEXT, "StatsBomb (share form: own)", STATSBOMB_DOCS, OPEN_PLAY_TEXT),
    Metric(
        "tackle_vs_dribbled_past",
        "rate",
        is_open_tackle,
        is_tackle_or_dribbled_past,
        "Tack/Dribbled Past %: tackles (outcomes Won, Success, Success In Play, Success Out, Lost, Lost In Play, Lost Out) / (tackles + Dribbled Past)",
        "StatsBomb",
        GLOSSARY,
        OPEN_PLAY_TEXT,
    ),
    Metric("dribbled_past_share", "share", is_dribbled_past, is_dribbled_past, "Dribbled Past events" + SHARE_TEXT + " (higher is worse)", "StatsBomb (share form: own)", GLOSSARY, OPEN_PLAY_TEXT),
    Metric(
        "aerial_win_rate",
        "rate",
        is_aerial_won,
        is_aerial,
        "aerial_won flags on Pass, Clearance, Shot, Miscontrol / (those + Duel Aerial Lost); all pitch areas, both phases",
        "StatsBomb",
        GLOSSARY,
        OPEN_PLAY_TEXT,
    ),
    Metric("foul_share", "share", is_foul, is_foul, "Foul Committed without the offensive flag" + SHARE_TEXT + " (higher is worse)", "StatsBomb (share form: own)", STATSBOMB_DOCS, OPEN_PLAY_TEXT + "; foul_committed.offensive excluded"),
    Metric(
        "foul_out_of_possession_share",
        "share",
        is_foul_out_of_possession,
        is_foul_out_of_possession,
        "Sensitivity: foul_share restricted to fouls with the opponent as possession_team",
        "own",
        STATSBOMB_DOCS,
        OPEN_PLAY_TEXT + "; offensive fouls and own-possession fouls excluded",
    ),
    Metric(
        "ball_recovery_share",
        "share",
        is_ball_recovery,
        is_ball_recovery,
        "Ball Recovery events without recovery_failure plus passes of type Recovery" + SHARE_TEXT,
        "StatsBomb (share form: own)",
        RECOVERY_ARTICLE,
        OPEN_PLAY_TEXT + "; recovery_failure excluded",
    ),
    Metric(
        "interception_share",
        "share",
        is_interception,
        is_interception,
        "Interception events (all outcomes) plus passes of type Interception" + SHARE_TEXT,
        "StatsBomb (share form: own)",
        STATSBOMB_DOCS,
        OPEN_PLAY_TEXT,
    ),
)
REGAIN_METRIC = "pressure_regain_rate"
COVER_METRIC = "cover_teammates_10yd"
NEAREST_METRIC = "nearest_teammate_distance"
FRAME_METRICS = {
    COVER_METRIC: ("cover", "Mean visible teammates within 10 yd of the actor and closer to the own goal line (x lower), at Tackle and Dribbled Past events"),
    NEAREST_METRIC: ("nearest", "Mean distance in yards to the nearest visible teammate at Tackle and Dribbled Past events"),
}


def regained_pressures(matches: list[pc.Match]) -> set[str]:
    teams = match_teams()
    found: set[str] = set()
    for match in matches:
        events = [e for e in match.events if e["period"] in pc.PERIODS]
        regains = regain_flags(events, teams[match.match_id])
        found |= {
            e["id"] for e in events if is_defending_pressure(e) and regained(e, regains[e["team"]["name"]], True)
        }
    return found


def build_metrics(matches: list[pc.Match]) -> tuple[Metric, ...]:
    successful = regained_pressures(matches)

    def is_regaining(event: dict) -> bool:
        return event["id"] in successful

    return tuple(
        Metric(**{**metric.__dict__, "numerator": is_regaining}) if metric.name == REGAIN_METRIC else metric
        for metric in METRICS
    )


def metric_per_match(matches: list[pc.Match], metric: Metric, periods: tuple[int, ...]) -> pd.DataFrame:
    return pc.per_match_ratio(matches, metric.numerator, metric.denominator, metric.kind == "rate", None, periods)


def frame_record(event: dict, frame: dict | None) -> dict:
    record = {"usable": False, "visible": np.nan, "cover": np.nan, "nearest": np.nan}
    if frame is None or not frame_has_valid_perspective(event, frame):
        return record
    players = frame["freeze_frame"]
    actor = next(p for p in players if p["actor"])["location"][:2]
    mates = [p["location"][:2] for p in players if p["teammate"] and not p["actor"]]
    distances = [math.dist(actor, mate) for mate in mates]
    half_disc = disc_points((actor[0], actor[1]), COVER_RADIUS)
    half_disc = half_disc[half_disc[:, 0] < actor[0]]
    record["usable"] = True
    record["visible"] = visible_share(frame, half_disc)
    record["cover"] = sum(1 for mate, d in zip(mates, distances) if d <= COVER_RADIUS and mate[0] < actor[0])
    record["nearest"] = min(distances) if distances else np.nan
    return record


def frame_events(matches: list[pc.Match]) -> pd.DataFrame:
    rows = []
    for match in matches:
        frames = load_frames(match.match_id)
        intervals = pc.intervals_by_player(match)
        for event in match.events:
            if not is_tackle_or_dribbled_past(event):
                continue
            team, player = event["team"]["name"], event["player"]["name"]
            if not any(i.covers(event) for i in intervals.get((team, player), [])):
                continue
            rows.append(
                {
                    "match_id": match.match_id,
                    "stage": match.stage,
                    "period": event["period"],
                    "index": event["index"],
                    "event_id": event["id"],
                    "team": team,
                    "player": player,
                    "event": "tackle" if is_tackle(event) else "dribbled_past",
                    **frame_record(event, frames.get(event["id"])),
                }
            )
    return pd.DataFrame(rows)


def frame_per_match(matches: list[pc.Match], frames: pd.DataFrame, column: str, visible_cut: float, periods: tuple[int, ...]) -> pd.DataFrame:
    used = frames[frames["usable"] & frames["period"].isin(periods) & frames[column].notna()]
    if visible_cut:
        used = used[used["visible"] >= visible_cut]
    sums = used.groupby(["match_id", "team", "player"])[column].agg(["sum", "count"])
    keys = [
        (match.match_id, team, player)
        for match in matches
        for (team, player), intervals in pc.intervals_by_player(match).items()
        if any(i.period in periods for i in intervals)
    ]
    table = sums.reindex(pd.MultiIndex.from_tuples(keys, names=["match_id", "team", "player"]), fill_value=0).reset_index()
    return table.rename(columns={"sum": "numerator", "count": "denominator"})[pc.PER_MATCH_COLUMNS]


def coverage_table(frames: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    regular = frames[frames["period"].isin(pc.REGULAR_PERIODS)]
    counts = regular.assign(full_view=regular["usable"] & (regular["visible"] >= VISIBLE_CUT)).groupby(["team", "player"], as_index=False).agg(
        events=("usable", "size"), usable=("usable", "sum"), full_view=("full_view", "sum")
    )
    counts["coverage"] = counts["usable"] / counts["events"]
    table = counts.merge(players[["team", "player", "group", "minutes_regular"]], on=["team", "player"])
    for group in table["group"].dropna().unique():
        peers = table[(table["team"] != TEAM) & (table["group"] == group) & (table["minutes_regular"] >= pc.MIN_MINUTES)]["coverage"]
        rows = (table["team"] == TEAM) & (table["group"] == group)
        iqr = peers.quantile(0.75) - peers.quantile(0.25)
        table.loc[rows, "peer_coverage_median"] = peers.median()
        table.loc[rows, "peer_coverage_iqr"] = iqr
        table.loc[rows, "context_only"] = (table.loc[rows, "coverage"] - peers.median()).abs() > iqr
    return table


def pooled_frames(frames: pd.DataFrame, players: pd.DataFrame, coverage: pd.DataFrame) -> pd.DataFrame:
    regular = frames[frames["period"].isin(pc.REGULAR_PERIODS)].merge(players[["team", "player", "group", "minutes_regular"]], on=["team", "player"])
    core = players[(players["team"] == TEAM) & (players["minutes_regular"].round() >= pc.CORE_MINUTES)]
    peers = regular[(regular["team"] != TEAM) & (regular["minutes_regular"] >= pc.MIN_MINUTES)]
    england = regular[(regular["team"] == TEAM) & regular["player"].isin(core["player"])]
    rows = []
    for side, sample in (("england_core", england), ("peers_180", peers)):
        for group, data in sample.groupby("group"):
            used = data[data["usable"]]
            rows.append(
                {
                    "level": "position_group",
                    "side": side,
                    "group": group,
                    "events": len(data),
                    "usable": len(used),
                    "coverage": len(used) / len(data),
                    COVER_METRIC: used["cover"].mean(),
                    "share_with_cover": (used["cover"] > 0).mean(),
                    NEAREST_METRIC: used["nearest"].mean(),
                    "frames_without_visible_teammate": int(used["nearest"].isna().sum()),
                }
            )
    by_player = []
    for row in coverage[(coverage["team"] == TEAM) & coverage["player"].isin(core["player"])].itertuples():
        used = england[(england["player"] == row.player) & england["usable"]]
        by_player.append(
            {
                "level": "player",
                "side": "england_core",
                "group": row.group,
                "player": row.player,
                "events": row.events,
                "usable": row.usable,
                "full_view": row.full_view,
                "coverage": row.coverage,
                "peer_coverage_median": row.peer_coverage_median,
                "peer_coverage_iqr": row.peer_coverage_iqr,
                "context_only": row.context_only,
                COVER_METRIC: used["cover"].mean(),
                "share_with_cover": (used["cover"] > 0).mean(),
                NEAREST_METRIC: used["nearest"].mean(),
                "frames_without_visible_teammate": int(used["nearest"].isna().sum()),
            }
        )
    return pd.DataFrame(by_player + rows)


def event_states(match: pc.Match) -> dict[int, str]:
    goals = goal_events(match.events, TEAM)
    return {e["index"]: STATE_LABELS[state_of(goal_diff_before(goals, e["index"]))] for e in match.events}


def minutes_by_state(matches: list[pc.Match]) -> dict[tuple[str, str], float]:
    totals: dict[tuple[str, str], float] = {}
    for match in matches:
        goals = goal_events(match.events, TEAM)
        by_index = {e["index"]: e for e in match.events}
        for interval in match.intervals:
            if interval.team != TEAM or interval.period not in pc.REGULAR_PERIODS:
                continue
            cuts = sorted(
                timestamp_seconds(by_index[g["index"]])
                for g in goals
                if g["period"] == interval.period
                and interval.start_seconds < timestamp_seconds(by_index[g["index"]]) < interval.end_seconds
            )
            diff = sum(
                1 if g["owner"] == "england" else -1
                for g in goals
                if g["period"] < interval.period
                or (g["period"] == interval.period and timestamp_seconds(by_index[g["index"]]) <= interval.start_seconds)
            )
            edges = [interval.start_seconds, *cuts, interval.end_seconds]
            for start, end in zip(edges, edges[1:]):
                key = (interval.player, STATE_LABELS[state_of(diff)])
                totals[key] = totals.get(key, 0.0) + (end - start) / 60
                diff += sum(
                    1 if g["owner"] == "england" else -1
                    for g in goals
                    if g["period"] == interval.period and timestamp_seconds(by_index[g["index"]]) == end
                )
    return totals


def state_per_match(matches: list[pc.Match], builder: Callable[[list[pc.Match]], pd.DataFrame], state: str) -> pd.DataFrame:
    filtered = []
    for match in matches:
        states = event_states(match)
        events = [e for e in match.events if states[e["index"]] == state]
        filtered.append(pc.Match(match.match_id, match.stage, events, match.intervals, match.starters))
    return builder(filtered)


def pooled_value(rows: pd.DataFrame) -> tuple[float, float, float]:
    numerator, denominator = rows["numerator"].sum(), rows["denominator"].sum()
    return numerator, denominator, numerator / denominator if denominator > 0 else np.nan


def robustness_rows(
    evaluated: pd.DataFrame,
    matches: list[pc.Match],
    per_match: dict[str, pd.DataFrame],
    builders: dict[str, Callable[[list[pc.Match]], pd.DataFrame]],
) -> pd.DataFrame:
    standouts = evaluated[evaluated["standout_main"] | evaluated["standout_strict"]]
    state_minutes = minutes_by_state(matches)
    stage_of_match = {m.match_id: "group" if m.stage == pc.GROUP_STAGE else "knockout" for m in matches}
    rows = []
    for metric in standouts["metric"].unique():
        by_state = {state: state_per_match(matches, builders[metric], state) for state in STATE_LABELS.values()}
        for _, standout in standouts[standouts["metric"] == metric].iterrows():
            def own(table: pd.DataFrame) -> pd.DataFrame:
                return table[(table["team"] == TEAM) & (table["player"] == standout["player"])]

            games = own(per_match[metric])
            left_out = [pooled_value(games[games["match_id"] != m])[2] for m in games["match_id"]]
            side = np.sign(standout["value"] - standout["median"])
            base = {"metric": metric, "player": standout["player"], "value": standout["value"], "peer_median": standout["median"]}
            rows.append(
                {
                    **base,
                    "cut": "leave_one_match_out",
                    "level": "all",
                    "min": np.nanmin(left_out),
                    "max": np.nanmax(left_out),
                    "side_ever_changes": bool(any(np.sign(v - standout["median"]) != side for v in left_out if not np.isnan(v))),
                }
            )
            cuts = [("game_state", state, own(table), state_minutes.get((standout["player"], state), 0.0)) for state, table in by_state.items()]
            cuts += [("stage", stage, games[games["match_id"].map(stage_of_match) == stage], np.nan) for stage in STAGE_BUCKETS]
            for cut, level, table, minutes in cuts:
                numerator, denominator, value = pooled_value(table)
                rows.append({**base, "cut": cut, "level": level, "numerator": numerator, "denominator": denominator, "cut_value": value, "minutes": minutes})
    return pd.DataFrame(rows)


def context_locations(matches: list[pc.Match], players: pd.DataFrame) -> pd.DataFrame:
    flags = {"dribbled_past": is_dribbled_past, "foul": is_foul, "aerial_lost": is_aerial_lost}
    rows = []
    for match in matches:
        for event in match.events:
            if event["team"]["name"] != TEAM:
                continue
            for kind in CONTEXT_KINDS:
                if not flags[kind](event):
                    continue
                x, y = event["location"][:2]
                rows.append(
                    {
                        "action": kind,
                        "player": event["player"]["name"],
                        "time": "regular" if event["period"] in pc.REGULAR_PERIODS else "extra_time",
                        "rival_lane": lane_of(PITCH_WIDTH - y),
                        "england_lane": lane_of(y),
                        "rival_third": third_of(PITCH_LENGTH - x),
                        "england_out_of_possession": event["possession_team"]["name"] != TEAM,
                    }
                )
    keys = ["action", "time", "player", "rival_lane", "england_lane", "rival_third", "england_out_of_possession"]
    table = pd.DataFrame(rows).groupby(keys).size().rename("count").reset_index()
    return table.merge(players[players["team"] == TEAM][["player", "group"]], on="player", how="left")


def group_rates(per_match: dict[str, pd.DataFrame], players: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    core = players[(players["team"] == TEAM) & (players["minutes_regular"].round() >= pc.CORE_MINUTES)]["player"]
    rows = []
    for name in names:
        table = pc.pooled_shares(per_match[name]).merge(players[["team", "player", "group", "minutes_regular"]], on=["team", "player"])
        samples = {
            "england_core": table[(table["team"] == TEAM) & table["player"].isin(core)],
            "peers_180": table[(table["team"] != TEAM) & (table["minutes_regular"] >= pc.MIN_MINUTES)],
        }
        for side, sample in samples.items():
            for group, data in sample.groupby("group"):
                numerator, denominator, value = pooled_value(data)
                rows.append(
                    {"metric": name, "side": side, "group": group, "players": len(data), "numerator": numerator, "denominator": denominator, "value": value}
                )
    return pd.DataFrame(rows)


def definitions_table(metrics: tuple[Metric, ...]) -> pd.DataFrame:
    rows = [
        {"metric": m.name, "kind": m.kind, "definition": m.definition, "source": m.source, "url_or_doc": m.reference, "exclusions": m.exclusions}
        for m in metrics
    ]
    rows += [
        {
            "metric": name,
            "kind": "rate",
            "definition": text,
            "source": "own",
            "url_or_doc": "Our own rule on StatsBomb 360 frames; the frames are described in StatsBomb Open Data 360 Frames v1.0.0",
            "exclusions": OPEN_PLAY_TEXT + "; frames without exactly one teammate actor at the event location excluded",
        }
        for name, (_, text) in FRAME_METRICS.items()
    ]
    rows.append(
        {
            "metric": "location_context",
            "kind": "count",
            "definition": "England Dribbled Past, non-offensive fouls and lost aerials by player, lane (rival attacking frame: rival left = England right) and third",
            "source": "own",
            "url_or_doc": "src/players_defending.py",
            "exclusions": OPEN_PLAY_TEXT,
        }
    )
    return pd.DataFrame(rows)


def save(table: pd.DataFrame, name: str) -> None:
    table.to_csv(PROCESSED_DIR / f"{PREFIX}_{name}.csv", index=False)


def export() -> dict[str, pd.DataFrame]:
    matches = [pc.without_england_opponents(match) for match in pc.load_matches()]
    players = pc.player_minutes(matches)
    metrics = build_metrics(matches)
    frames = frame_events(matches)
    builders: dict[str, Callable[[list[pc.Match]], pd.DataFrame]] = {
        m.name: (lambda subset, metric=m: metric_per_match(subset, metric, pc.REGULAR_PERIODS)) for m in metrics
    }
    kinds = {m.name: (m.kind, True) for m in metrics}
    for name, (column, _) in FRAME_METRICS.items():
        builders[name] = lambda subset, column=column: frame_per_match(
            subset, frames[frame_mask(frames, subset)], column, 0.0, pc.REGULAR_PERIODS
        )
        kinds[name] = ("rate", False)

    per_match = {name: builder(matches) for name, builder in builders.items()}
    extra = {m.name: metric_per_match(matches, m, pc.EXTRA_TIME_PERIODS) for m in metrics}
    extra |= {name: frame_per_match(matches, frames, column, 0.0, pc.EXTRA_TIME_PERIODS) for name, (column, _) in FRAME_METRICS.items()}

    evaluated, distributions, peer_flags, chances = [], [], [], []
    for name, table in per_match.items():
        kind, proportion = kinds[name]
        result = pc.evaluate_metric(table, players, BLOCK, name, kind, proportion)
        pooled = pc.pooled_shares(extra[name])
        pooled = pooled[pooled["team"] == TEAM].drop(columns="team")
        pooled = pooled.rename(columns={c: f"extra_time_{c}" for c in ("numerator", "denominator", "value")})
        result = result.merge(pooled, on="player", how="left")
        peers = pc.peer_standouts(table, players, BLOCK, name, kind)
        evaluated.append(result)
        distributions.append(pc.peer_distribution(table, players, kind).assign(metric=name))
        peer_flags.append(peers)
        chances.append(pc.chance_check(result, peers).assign(metric=name))
    evaluated_table = pd.concat(evaluated, ignore_index=True)
    peer_table = pd.concat(peer_flags, ignore_index=True)
    chances.append(pc.chance_check(evaluated_table, peer_table).assign(metric="all"))

    coverage = coverage_table(frames, players)
    england_context = coverage[coverage["team"] == TEAM].set_index("player")["context_only"]
    evaluated_table["context_only"] = evaluated_table["player"].map(england_context).where(evaluated_table["metric"].isin(list(FRAME_METRICS)))

    frame_rows = pooled_frames(frames, players, coverage)
    full_view = [
        pc.evaluate_metric(
            frame_per_match(matches, frames, column, VISIBLE_CUT, pc.REGULAR_PERIODS), players, BLOCK, f"{name}_visible90", "rate", False
        )
        for name, (column, _) in FRAME_METRICS.items()
    ]
    frame_rows = pd.concat([frame_rows, pd.concat(full_view).assign(level="sensitivity_visible90", side="england_core")], ignore_index=True)

    tables = {
        "evaluated": evaluated_table,
        "per_match": pd.concat([t.assign(metric=name) for name, t in per_match.items()], ignore_index=True),
        "peers": pd.concat(distributions, ignore_index=True),
        "peer_standouts": peer_table,
        "chance": pd.concat(chances, ignore_index=True),
        "robustness": robustness_rows(evaluated_table, matches, per_match, builders),
        "group_rates": group_rates(per_match, players, [m.name for m in metrics if m.kind == "rate"]),
        "360": frame_rows,
        "360_coverage": coverage,
        "locations": context_locations(matches, players),
        "definitions": definitions_table(metrics),
    }
    for name, table in tables.items():
        save(table, name)
    return tables


def frame_mask(frames: pd.DataFrame, subset: list[pc.Match]) -> pd.Series:
    wanted = {(match.match_id, e["index"]) for match in subset for e in match.events}
    return pd.Series([key in wanted for key in zip(frames["match_id"], frames["index"])], index=frames.index)


if __name__ == "__main__":
    export()
