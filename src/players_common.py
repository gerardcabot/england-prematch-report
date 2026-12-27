from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from build_up import PROCESSED_DIR, STAGE_LEVELS, load_match, stage_of, timestamp_seconds
from download_data import all_match_ids
from england_positions import TEAM

MINUTES_FILE = PROCESSED_DIR / "players_minutes.csv"
PEER_COUNTS_FILE = PROCESSED_DIR / "players_peer_counts.csv"

REGULAR_PERIODS = (1, 2)
EXTRA_TIME_PERIODS = (3, 4)
PERIODS = REGULAR_PERIODS + EXTRA_TIME_PERIODS
RED_CARDS = ("Red Card", "Second Yellow")
MIN_MINUTES = 180
MINUTE_THRESHOLDS = (90, 180, 270)
SENSITIVITY_MINUTES = (90, 270)
CORE_MINUTES = 390
MIN_ATTEMPTS = 15
WILSON_Z = 1.959963984540054
KINDS = ("share", "rate")
PER_MATCH_COLUMNS = ["match_id", "team", "player", "numerator", "denominator"]
STANDOUT_BOUNDS = {
    "standout_main": ("q1", "q3"),
    "standout_loose": ("tercile_1", "tercile_2"),
    "standout_strict": ("p10", "p90"),
}
GROUP_STAGE = STAGE_LEVELS[0]
QUANTILES = {
    "p10": 0.10,
    "q1": 0.25,
    "tercile_1": 1 / 3,
    "tercile_2": 2 / 3,
    "q3": 0.75,
    "p90": 0.90,
}
POSITION_GROUPS = {
    "goalkeeper": ("Goalkeeper",),
    "centre_back": ("Center Back", "Left Center Back", "Right Center Back"),
    "full_back": ("Left Back", "Right Back", "Left Wing Back", "Right Wing Back"),
    "midfielder": (
        "Center Defensive Midfield",
        "Left Defensive Midfield",
        "Right Defensive Midfield",
        "Center Midfield",
        "Left Center Midfield",
        "Right Center Midfield",
    ),
    "attacking_mid_wide": (
        "Center Attacking Midfield",
        "Left Attacking Midfield",
        "Right Attacking Midfield",
        "Left Midfield",
        "Right Midfield",
        "Left Wing",
        "Right Wing",
    ),
    "striker": ("Center Forward", "Left Center Forward", "Right Center Forward", "Secondary Striker"),
}
GROUP_OF_POSITION = {position: group for group, positions in POSITION_GROUPS.items() for position in positions}

PlayerKey = tuple[str, str]
EventFlag = Callable[[dict], bool]
EventWeight = Callable[[dict], float]


@dataclass(frozen=True)
class Interval:
    match_id: int
    team: str
    player: str
    period: int
    position: str
    start_index: int
    end_index: int
    start_seconds: float
    end_seconds: float

    @property
    def minutes(self) -> float:
        return (self.end_seconds - self.start_seconds) / 60

    def covers(self, event: dict) -> bool:
        return event["period"] == self.period and self.start_index <= event["index"] <= self.end_index


@dataclass(frozen=True)
class Match:
    match_id: int
    stage: str
    events: list[dict]
    intervals: list[Interval]
    starters: dict[PlayerKey, str]


def group_of_position(position: str) -> str:
    if position not in GROUP_OF_POSITION:
        raise ValueError(f"Unknown StatsBomb position: {position}")
    return GROUP_OF_POSITION[position]


def card_of(event: dict) -> str | None:
    details = event.get("foul_committed") or event.get("bad_behaviour") or {}
    return details.get("card", {}).get("name")


def period_ends(events: list[dict]) -> dict[int, tuple[int, float]]:
    ends: dict[int, tuple[int, float]] = {}
    for event in events:
        if event["type"]["name"] == "Half End" and event["period"] in PERIODS:
            index, seconds = ends.get(event["period"], (0, 0.0))
            ends[event["period"]] = (max(index, event["index"]), max(seconds, timestamp_seconds(event)))
    return ends


class PitchTracker:
    def __init__(self, match_id: int) -> None:
        self.match_id = match_id
        self.positions: dict[PlayerKey, str] = {}
        self.open: dict[PlayerKey, tuple[int, float, str]] = {}
        self.intervals: list[Interval] = []

    def enter(self, key: PlayerKey, index: int, seconds: float) -> None:
        if key not in self.open:
            self.open[key] = (index, seconds, self.positions[key])

    def leave(self, key: PlayerKey, index: int, seconds: float, period: int) -> None:
        if key in self.open:
            start_index, start_seconds, position = self.open.pop(key)
            self.intervals.append(
                Interval(self.match_id, *key, period, position, start_index, index, start_seconds, seconds)
            )

    def move(self, key: PlayerKey, position: str, index: int, seconds: float, period: int) -> None:
        if self.positions.get(key) == position:
            return
        self.positions[key] = position
        if key in self.open:
            self.leave(key, index, seconds, period)
            self.enter(key, index, seconds)

    def apply(self, event: dict) -> None:
        kind = event["type"]["name"]
        team = event["team"]["name"]
        index, period, seconds = event["index"], event["period"], timestamp_seconds(event)
        key = (team, event.get("player", {}).get("name"))
        if kind == "Starting XI":
            for entry in event["tactics"]["lineup"]:
                starter = (team, entry["player"]["name"])
                self.positions[starter] = entry["position"]["name"]
                self.enter(starter, index, seconds)
        elif kind == "Tactical Shift":
            for entry in event["tactics"]["lineup"]:
                self.move((team, entry["player"]["name"]), entry["position"]["name"], index, seconds, period)
        elif kind == "Substitution":
            replacement = (team, event["substitution"]["replacement"]["name"])
            self.positions[replacement] = self.positions[key]
            self.leave(key, index, seconds, period)
            self.enter(replacement, index, seconds)
        elif kind == "Player Off":
            self.leave(key, index, seconds, period)
        elif kind == "Player On":
            self.enter(key, index, seconds)
        elif card_of(event) in RED_CARDS:
            self.leave(key, index, seconds, period)


def pitch_intervals(match_id: int, events: list[dict]) -> list[Interval]:
    tracker = PitchTracker(match_id)
    ends = period_ends(events)
    ordered = sorted(events, key=lambda e: e["index"])
    for event in (e for e in ordered if e["type"]["name"] == "Starting XI"):
        tracker.apply(event)
    for period in sorted(ends):
        in_period = [e for e in ordered if e["period"] == period]
        for key, (_, _, position) in list(tracker.open.items()):
            tracker.open[key] = (in_period[0]["index"], 0.0, position)
        for event in in_period:
            if event["type"]["name"] != "Starting XI":
                tracker.apply(event)
        still_on = list(tracker.open)
        for key in still_on:
            tracker.leave(key, *ends[period], period)
        for key in still_on:
            tracker.enter(key, 0, 0.0)
    return tracker.intervals


def starting_positions(events: list[dict]) -> dict[PlayerKey, str]:
    return {
        (event["team"]["name"], entry["player"]["name"]): entry["position"]["name"]
        for event in events
        if event["type"]["name"] == "Starting XI"
        for entry in event["tactics"]["lineup"]
    }


def load_matches() -> list[Match]:
    stages = stage_of()
    matches = []
    for match_id in all_match_ids():
        events = load_match(match_id)
        intervals = pitch_intervals(match_id, events)
        events = [e for e in events if e["period"] in PERIODS]
        matches.append(Match(match_id, stages[match_id], events, intervals, starting_positions(events)))
    return matches


def is_england_match(match: Match) -> bool:
    return any(team == TEAM for team, _ in match.starters)


def without_england_opponents(match: Match) -> Match:
    if not is_england_match(match):
        return match
    return replace(
        match,
        intervals=[interval for interval in match.intervals if interval.team == TEAM],
        starters={key: position for key, position in match.starters.items() if key[0] == TEAM},
    )


def interval_table(matches: list[Match]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "match_id": i.match_id,
            "team": i.team,
            "player": i.player,
            "period": i.period,
            "position": i.position,
            "group": group_of_position(i.position),
            "minutes": i.minutes,
        }
        for match in matches
        for i in match.intervals
    )


def start_table(matches: list[Match]) -> pd.DataFrame:
    return pd.DataFrame(
        {"match_id": match.match_id, "team": team, "player": player, "position": position}
        for match in matches
        for (team, player), position in match.starters.items()
    )


def primary_positions(starts: pd.DataFrame, intervals: pd.DataFrame) -> pd.DataFrame:
    keys = ["team", "player", "position"]
    counts = starts.groupby(keys).size().rename("position_starts").reset_index()
    minutes = intervals.groupby(keys)["minutes"].sum().rename("position_minutes").reset_index()
    counts = counts.merge(minutes, on=keys, how="left")
    top = counts.groupby(["team", "player"])["position_starts"].transform("max")
    leaders = counts[counts["position_starts"] == top].copy()
    tied = leaders.groupby(["team", "player"])["position"].transform(lambda p: " / ".join(sorted(p)))
    leaders["tied_positions"] = tied.where(tied.str.contains(" / "), None)
    leaders = leaders.sort_values("position_minutes", ascending=False).drop_duplicates(["team", "player"])
    return leaders.rename(columns={"position": "primary_position"})[
        ["team", "player", "primary_position", "tied_positions"]
    ]


def player_minutes(matches: list[Match]) -> pd.DataFrame:
    intervals = interval_table(matches)
    starts = start_table(matches)
    keys = ["team", "player"]
    extra = intervals["period"].isin(EXTRA_TIME_PERIODS)
    totals = intervals.assign(
        minutes_regular=intervals["minutes"].where(~extra, 0.0),
        minutes_extra_time=intervals["minutes"].where(extra, 0.0),
    )
    players = totals.groupby(keys).agg(
        minutes=("minutes", "sum"),
        minutes_regular=("minutes_regular", "sum"),
        minutes_extra_time=("minutes_extra_time", "sum"),
        matches=("match_id", "nunique"),
    )
    players["starts"] = starts.groupby(keys).size().reindex(players.index, fill_value=0)
    players = players.reset_index().merge(primary_positions(starts, intervals), on=keys, how="left")
    players["group"] = players["primary_position"].map(group_of_position, na_action="ignore")
    in_group = intervals[intervals["period"].isin(REGULAR_PERIODS)].merge(players[keys + ["group"]], on=keys + ["group"])
    group_minutes = in_group.groupby(keys)["minutes"].sum().rename("group_minutes").reset_index()
    players = players.merge(group_minutes, on=keys, how="left")
    share = players.pop("group_minutes").fillna(0.0) / players["minutes_regular"].where(players["minutes_regular"] > 0)
    players["share_in_group"] = share.where(players["group"].notna())
    return players.sort_values(["team", "minutes"], ascending=[True, False]).reset_index(drop=True)


def intervals_by_player(match: Match) -> dict[PlayerKey, list[Interval]]:
    grouped: dict[PlayerKey, list[Interval]] = {}
    for interval in match.intervals:
        grouped.setdefault((interval.team, interval.player), []).append(interval)
    return grouped


def match_ratio_rows(
    match: Match,
    numerator_flag: EventFlag,
    denominator_flag: EventFlag,
    own_denominator: bool,
    weight: EventWeight | None,
    periods: tuple[int, ...],
) -> list[dict]:
    events = [e for e in match.events if e["period"] in periods]
    numerators: dict[str, list[dict]] = {}
    denominators: dict[str, list[dict]] = {}
    for event in events:
        if numerator_flag(event):
            numerators.setdefault(event["team"]["name"], []).append(event)
        if denominator_flag(event):
            denominators.setdefault(event["team"]["name"], []).append(event)
    rows = []
    for (team, player), intervals in intervals_by_player(match).items():
        spells = [i for i in intervals if i.period in periods]
        if not spells:
            continue

        def on_pitch(candidates: list[dict]) -> list[dict]:
            return [e for e in candidates if any(i.covers(e) for i in spells)]

        def own(candidates: list[dict]) -> list[dict]:
            return [e for e in candidates if e.get("player", {}).get("name") == player]

        numerator = own(on_pitch(numerators.get(team, [])))
        denominator = on_pitch(denominators.get(team, []))
        if own_denominator:
            denominator = own(denominator)
        weigh_denominator = weight is not None and not own_denominator
        rows.append(
            {
                "match_id": match.match_id,
                "team": team,
                "player": player,
                "numerator": len(numerator) if weight is None else sum(map(weight, numerator), 0.0),
                "denominator": sum(map(weight, denominator), 0.0) if weigh_denominator else len(denominator),
            }
        )
    return rows


def per_match_ratio(
    matches: list[Match],
    numerator_flag: EventFlag,
    denominator_flag: EventFlag,
    own_denominator: bool,
    weight: EventWeight | None = None,
    periods: tuple[int, ...] = REGULAR_PERIODS,
) -> pd.DataFrame:
    if periods not in (REGULAR_PERIODS, EXTRA_TIME_PERIODS):
        raise ValueError(f"Regular and extra time are never mixed: {periods}")
    return pd.DataFrame(
        (
            row
            for match in matches
            for row in match_ratio_rows(match, numerator_flag, denominator_flag, own_denominator, weight, periods)
        ),
        columns=PER_MATCH_COLUMNS,
    )


def per_match_shares(matches: list[Match], flag: EventFlag, periods: tuple[int, ...] = REGULAR_PERIODS) -> pd.DataFrame:
    return per_match_ratio(matches, flag, flag, False, None, periods)


def pooled_shares(per_match: pd.DataFrame) -> pd.DataFrame:
    pooled = per_match.groupby(["team", "player"], as_index=False)[["numerator", "denominator"]].sum()
    pooled["value"] = pooled["numerator"] / pooled["denominator"].where(pooled["denominator"] > 0)
    return pooled


def consistency(per_match: pd.DataFrame, team: str, player: str, peer_median: float) -> tuple[int, int]:
    own = per_match[(per_match["team"] == team) & (per_match["player"] == player) & (per_match["denominator"] > 0)]
    if own.empty:
        return 0, 0
    pooled = own["numerator"].sum() / own["denominator"].sum()
    sides = np.sign(own["numerator"] / own["denominator"] - peer_median)
    return int((sides == np.sign(pooled - peer_median)).sum()), len(own)


def checked_per_match(per_match: pd.DataFrame) -> pd.DataFrame:
    missing = set(PER_MATCH_COLUMNS) - set(per_match.columns)
    if missing:
        raise ValueError(f"Per-match table lacks columns: {sorted(missing)}")
    if per_match.duplicated(["match_id", "team", "player"]).any():
        raise ValueError("Per-match table has duplicated player-match rows")
    return per_match[PER_MATCH_COLUMNS]


def metric_table(per_match: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    columns = ["team", "player", "group", "minutes_regular", "share_in_group"]
    return pooled_shares(checked_per_match(per_match)).merge(players[columns], on=["team", "player"])


def has_enough_attempts(values: pd.Series, kind: str, min_attempts: int) -> pd.Series:
    if kind not in KINDS:
        raise ValueError(f"Unknown metric kind: {kind}")
    return values >= (min_attempts if kind == "rate" else 0)


def reference_pool(table: pd.DataFrame, kind: str, group: str, min_minutes: float, min_attempts: int) -> pd.DataFrame:
    return table[
        (table["team"] != TEAM)
        & (table["group"] == group)
        & (table["minutes_regular"] >= min_minutes)
        & table["value"].notna()
        & has_enough_attempts(table["denominator"], kind, min_attempts)
    ]


def is_outside(value: float, low: float, high: float) -> bool:
    below = value < low and not np.isclose(value, low)
    above = value > high and not np.isclose(value, high)
    return bool(below or above)


def wilson_interval(successes: float, attempts: float) -> tuple[float, float]:
    if attempts <= 0:
        return np.nan, np.nan
    share = successes / attempts
    scale = 1 + WILSON_Z**2 / attempts
    centre = (share + WILSON_Z**2 / (2 * attempts)) / scale
    half = WILSON_Z * np.sqrt(share * (1 - share) / attempts + WILSON_Z**2 / (4 * attempts**2)) / scale
    return float(centre - half), float(centre + half)


def judge_player(row: pd.Series, per_match: pd.DataFrame, peers: pd.Series, enough: bool) -> dict:
    value = row["value"]
    n = len(peers)
    median = float(peers.median()) if n else np.nan
    quantiles = {name: float(peers.quantile(q)) if n else np.nan for name, q in QUANTILES.items()}
    comparable = bool(n) and not np.isnan(value)
    same, played = consistency(per_match, row["team"], row["player"], median) if comparable else (0, 0)
    repeats = played > 0 and same / played > 0.5
    ties = np.isclose(peers, value) if comparable else np.zeros(n, dtype=bool)
    above = int(((peers > value) & ~ties).sum()) if comparable else 0
    below = int(((peers < value) & ~ties).sum()) if comparable else 0
    return {
        "n": n,
        "mean": float(peers.mean()) if n else np.nan,
        "median": median,
        **quantiles,
        "rank": above + 1 if comparable else None,
        "total": n + 1 if comparable else None,
        "percentile": (below + 0.5 * ties.sum()) / n * 100 if comparable else np.nan,
        "matches_same_side": same,
        "matches": played,
        **{
            level: enough and comparable and repeats and is_outside(value, quantiles[low], quantiles[high])
            for level, (low, high) in STANDOUT_BOUNDS.items()
        },
    }


def evaluate_metric(
    per_match: pd.DataFrame,
    players: pd.DataFrame,
    block: str,
    metric: str,
    kind: str,
    proportion: bool = True,
    min_minutes: float = MIN_MINUTES,
    min_attempts: int = MIN_ATTEMPTS,
) -> pd.DataFrame:
    table = metric_table(per_match, players)
    core = players[(players["team"] == TEAM) & (players["minutes_regular"].round() >= CORE_MINUTES)]
    core = core[["team", "player", "group", "minutes_regular", "share_in_group"]].merge(
        table[["team", "player", "numerator", "denominator", "value"]], on=["team", "player"], how="left"
    )
    core[["numerator", "denominator"]] = core[["numerator", "denominator"]].fillna(0)
    integral = bool((per_match["numerator"] % 1 == 0).all())
    rows = []
    for _, row in core.iterrows():
        enough = bool(has_enough_attempts(pd.Series([row["denominator"]]), kind, min_attempts).iloc[0])
        peers = reference_pool(table, kind, row["group"], min_minutes, min_attempts)["value"].astype(float)
        result = {
            "block": block,
            "metric": metric,
            "kind": kind,
            **row[["player", "group", "minutes_regular", "share_in_group", "numerator", "denominator", "value"]],
            **judge_player(row, per_match, peers, enough),
            "enough_attempts": enough,
        }
        if kind == "rate" and proportion and integral:
            result["ci_low"], result["ci_high"] = wilson_interval(row["numerator"], row["denominator"])
        else:
            result["ci_low"], result["ci_high"] = np.nan, np.nan
        for threshold in SENSITIVITY_MINUTES:
            other = reference_pool(table, kind, row["group"], threshold, min_attempts)["value"].astype(float)
            judged = judge_player(row, per_match, other, enough)
            result.update({f"{name}_{threshold}": judged[name] for name in ("standout_main", "rank", "total")})
        rows.append(result)
    return pd.DataFrame(rows)


def peer_distribution(
    per_match: pd.DataFrame,
    players: pd.DataFrame,
    kind: str,
    min_minutes: float = MIN_MINUTES,
    min_attempts: int = MIN_ATTEMPTS,
) -> pd.DataFrame:
    table = metric_table(per_match, players)
    eligible = (table["minutes_regular"] >= min_minutes) & has_enough_attempts(table["denominator"], kind, min_attempts)
    kept = table[table["group"].notna() & table["value"].notna() & (eligible | (table["team"] == TEAM))]
    columns = ["team", "player", "group", "minutes_regular", "numerator", "denominator", "value"]
    return kept[columns].sort_values(["group", "value"], ascending=[True, False]).reset_index(drop=True)


def peer_standouts(
    per_match: pd.DataFrame,
    players: pd.DataFrame,
    block: str,
    metric: str,
    kind: str,
    min_minutes: float = MIN_MINUTES,
    min_attempts: int = MIN_ATTEMPTS,
) -> pd.DataFrame:
    table = metric_table(per_match, players)
    by_player = dict(tuple(checked_per_match(per_match).groupby(["team", "player"])))
    rows = []
    for group in POSITION_GROUPS:
        pool = reference_pool(table, kind, group, min_minutes, min_attempts)
        for index, row in pool.iterrows():
            rest = pool.drop(index)["value"].astype(float)
            judged = judge_player(row, by_player[(row["team"], row["player"])], rest, True)
            rows.append(
                {
                    "block": block,
                    "metric": metric,
                    "team": row["team"],
                    **row[["player", "group", "minutes_regular", "value"]],
                    **judged,
                }
            )
    return pd.DataFrame(rows)


def chance_check(evaluated: pd.DataFrame, peers: pd.DataFrame) -> pd.DataFrame:
    pairs = ["block", "metric", "group"]
    england = evaluated[evaluated["enough_attempts"] & (evaluated["matches"] > 0)]
    matched = england.iloc[0:0] if peers.empty else peers.merge(england[pairs].drop_duplicates(), on=pairs)
    matched = matched[matched["matches"] > 0]
    samples = {
        "england": england,
        "peers": matched,
        "peers_core_minutes": matched[matched["minutes_regular"].round() >= CORE_MINUTES],
    }
    return pd.DataFrame(
        {
            "sample": name,
            "level": level,
            "standouts": int(sample[level].sum()),
            "eligible_pairs": len(sample),
            "rate": sample[level].mean() if len(sample) else np.nan,
        }
        for name, sample in samples.items()
        for level in STANDOUT_BOUNDS
    )


def group_stage_only_teams(matches: list[Match]) -> set[str]:
    group_teams = {team for m in matches if m.stage == GROUP_STAGE for team, _ in m.starters}
    knockout_teams = {team for m in matches if m.stage != GROUP_STAGE for team, _ in m.starters}
    return group_teams - knockout_teams


def peer_counts(players: pd.DataFrame, early_exits: set[str]) -> pd.DataFrame:
    others = players[(players["team"] != TEAM) & players["group"].notna()]
    rows = []
    for group in POSITION_GROUPS:
        for threshold in MINUTE_THRESHOLDS:
            pool = others[(others["group"] == group) & (others["minutes_regular"] >= threshold)]
            rows.append(
                {
                    "group": group,
                    "min_minutes": threshold,
                    "n_players": len(pool),
                    "n_teams": pool["team"].nunique(),
                    "share_group_stage_only": pool["team"].isin(early_exits).mean(),
                }
            )
    return pd.DataFrame(rows)


def missing_minutes(match: Match, team: str) -> float:
    ends = period_ends(match.events)
    lengths = {period: seconds for period, (_, seconds) in ends.items()}

    def elapsed(event: dict) -> float:
        return sum(s for p, s in lengths.items() if p < event["period"]) + timestamp_seconds(event)

    total = sum(lengths.values())
    on = {player for name, player in match.starters if name == team}
    off_since: dict[str, float] = {}
    missing = 0.0
    for event in match.events:
        if event["team"]["name"] != team or "player" not in event:
            continue
        kind, player, now = event["type"]["name"], event["player"]["name"], elapsed(event)
        if card_of(event) in RED_CARDS and player in on:
            on.discard(player)
            missing += total - off_since.pop(player, now)
        elif kind == "Player Off" and player in on:
            off_since[player] = now
        elif kind == "Player On" and player in off_since:
            missing += now - off_since.pop(player)
        elif kind == "Substitution":
            if player in off_since:
                missing += now - off_since.pop(player)
            on.discard(player)
            on.add(event["substitution"]["replacement"]["name"])
    missing += sum(total - since for since in off_since.values())
    return missing / 60


def minutes_check(matches: list[Match]) -> pd.DataFrame:
    rows = []
    for match in matches:
        duration = sum(seconds for _, seconds in period_ends(match.events).values()) / 60
        for team in sorted({team for team, _ in match.starters}):
            observed = sum(i.minutes for i in match.intervals if i.team == team)
            missing = missing_minutes(match, team)
            rows.append(
                {
                    "match_id": match.match_id,
                    "team": team,
                    "duration": duration,
                    "player_minutes": observed,
                    "missing_minutes": missing,
                    "residual": observed - (11 * duration - missing),
                }
            )
    return pd.DataFrame(rows)


def pass_share_check(matches: list[Match], periods: tuple[int, ...]) -> pd.DataFrame:
    def is_pass(event: dict) -> bool:
        return event["type"]["name"] == "Pass"

    shares = per_match_shares(matches, is_pass, periods)
    totals = pd.DataFrame(
        {"match_id": m.match_id, "team": e["team"]["name"]}
        for m in matches
        for e in m.events
        if e["period"] in periods and is_pass(e)
    ).value_counts()
    summed = shares.groupby(["match_id", "team"])["numerator"].sum()
    return pd.DataFrame({"team_passes": totals, "share_sum": summed / totals.reindex(summed.index)}).reset_index()


def actions_outside_intervals(matches: list[Match]) -> pd.DataFrame:
    rows = []
    for match in matches:
        grouped = intervals_by_player(match)
        for event in match.events:
            if "player" not in event or event["type"]["name"] in ("Substitution", "Player Off", "Player On"):
                continue
            key = (event["team"]["name"], event["player"]["name"])
            if not any(i.covers(event) for i in grouped.get(key, [])):
                rows.append(
                    {
                        "match_id": match.match_id,
                        "team": key[0],
                        "player": key[1],
                        "period": event["period"],
                        "minute": event["minute"],
                        "type": event["type"]["name"],
                    }
                )
    return pd.DataFrame(rows, columns=["match_id", "team", "player", "period", "minute", "type"])


def red_cards(matches: list[Match]) -> pd.DataFrame:
    rows = []
    for match in matches:
        grouped = intervals_by_player(match)
        for event in match.events:
            if card_of(event) in RED_CARDS:
                key = (event["team"]["name"], event["player"]["name"])
                rows.append(
                    {
                        "match_id": match.match_id,
                        "team": key[0],
                        "player": key[1],
                        "card": card_of(event),
                        "period": event["period"],
                        "minute": event["minute"],
                        "was_on_pitch": any(i.covers(event) for i in grouped.get(key, [])),
                        "minutes_played": sum(i.minutes for i in grouped.get(key, [])),
                    }
                )
    return pd.DataFrame(rows)


def run_checks(matches: list[Match]) -> None:
    minutes = minutes_check(matches)
    print(f"team-matches: {len(minutes)}, max abs minutes residual: {minutes['residual'].abs().max():.6f}")
    print(minutes[minutes["missing_minutes"] > 0].to_string(index=False))
    for periods in (REGULAR_PERIODS, EXTRA_TIME_PERIODS):
        shares = pass_share_check(matches, periods)
        low, high = shares["share_sum"].min(), shares["share_sum"].max()
        print(f"pass share sums, periods {periods}: {len(shares)} team-matches, min {low:.6f}, max {high:.6f}")
    print("actions outside intervals:")
    print(actions_outside_intervals(matches).to_string(index=False))
    print(red_cards(matches).to_string(index=False))


def export() -> tuple[pd.DataFrame, pd.DataFrame]:
    matches = load_matches()
    players = player_minutes(matches)
    counts = peer_counts(players, group_stage_only_teams(matches))
    players.to_csv(MINUTES_FILE, index=False)
    counts.to_csv(PEER_COUNTS_FILE, index=False)
    return players, counts


if __name__ == "__main__":
    players, counts = export()
    print(players[players["team"] == TEAM].to_string(index=False))
    print(players[players["tied_positions"].notna()][["team", "player", "primary_position", "tied_positions"]].to_string(index=False))
    print(counts.to_string(index=False))
    run_checks(load_matches())
