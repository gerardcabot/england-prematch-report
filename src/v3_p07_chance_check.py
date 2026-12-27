from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from math import hypot, pi

import numpy as np
import pandas as pd

import players_connections as connections
import players_defending as defending
import players_pressure_target as pressure_target
import players_threat as threat
from build_up import FINAL_THIRD_X, HALFWAY_X, PROCESSED_DIR, lane_of
from england_positions import TEAM, display_names
from final_third_attack import in_box, xt_value
from players_common import REGULAR_PERIODS, Match, interval_table, per_match_ratio, player_minutes, start_table
from players_connections import is_progressive_carry, is_progressive_pass
from players_pressure_target import is_open_pass, outcome_of
from possession_style import FORWARD_ANGLE
from v3_p07_players import (
    ELEVEN,
    FACTS,
    FEET,
    KEYS,
    PREFIX,
    fine_group,
    is_central_full_back_receipt,
    is_central_receipt,
    is_forward_pass,
    is_full_back_receipt,
    is_long_pass,
    is_receipt,
    load_comparison_matches,
    main_groups,
    minimum_minutes,
    order_by_minutes,
)

DRAWS = 1_000_000
SEED = 2024
CHUNKS = 100
WORKERS = 8
QUARTILES = (0.25, 0.5, 0.75)
CUT = 0.05
Flag = Callable[[dict], bool]
Weight = Callable[[dict], float]
CHANCE_DEFINITIONS = {
    "measures": "All the measures looked at for each player: 42 from an earlier list and 47 new ones. Many overlap.",
    "score": "Distance to the peer median, in widths of the middle half of the peers, after removing the match that helps the player most.",
    "p_any": f"Chance that an invented player has any measure as extreme as this one. {DRAWS:,} invented players per England player: matches drawn "
    "from players of the other 23 teams in the same position group, with the same number of starts and substitute appearances. Matches against England are left out.",
    "draws, seed": f"{DRAWS:,} invented players for each of the {ELEVEN} England players, from one random generator with the fixed seed {SEED}.",
    "passes": f"p_any < {CUT}.",
}


@dataclass(frozen=True)
class Measure:
    numerator: Flag
    denominator: Flag
    own: bool = True
    weight: Weight | None = None


def kind(event: dict) -> str:
    return event["type"]["name"]


def both(*flags: Flag) -> Flag:
    return lambda event: all(flag(event) for flag in flags)


def share(flag: Flag, weight: Weight | None = None) -> Measure:
    return Measure(flag, flag, False, weight)


def is_completed(event: dict) -> bool:
    return is_open_pass(event) and outcome_of(event) is None


def is_carry(event: dict) -> bool:
    return kind(event) == "Carry"


def is_pressed(event: dict) -> bool:
    return bool(event.get("under_pressure"))


def own_side(event: dict) -> str | None:
    position = event.get("position", {}).get("name", "")
    return next((side for side in ("left", "right") if position.startswith(side.title())), None)


def has_side(event: dict) -> bool:
    return own_side(event) is not None


def from_x(limit: float) -> Flag:
    return lambda event: "location" in event and event["location"][0] >= limit


def end_of(event: dict) -> list[float]:
    return event["pass" if kind(event) == "Pass" else "carry"]["end_location"]


def xt_gain(event: dict) -> float:
    return max(0.0, xt_value(*end_of(event)[:2]) - xt_value(*event["location"][:2]))


def move_length(event: dict) -> float:
    return hypot(end_of(event)[0] - event["location"][0], end_of(event)[1] - event["location"][1])


def goal_distance(event: dict) -> float:
    return hypot(120 - event["location"][0], 40 - event["location"][1])


def foot_of(event: dict) -> str | None:
    name = event["pass"].get("body_part", {}).get("name") if is_open_pass(event) else None
    return name if name in FEET else None


def is_footed(event: dict) -> bool:
    return foot_of(event) is not None


def is_bad_touch(event: dict) -> bool:
    return kind(event) in ("Miscontrol", "Dispossessed")


def is_on_ball(event: dict) -> bool:
    return is_open_pass(event) or kind(event) in ("Dribble", "Miscontrol", "Dispossessed", "Shot")


def is_through_ball(event: dict) -> bool:
    details = event["pass"]
    return bool(details.get("through_ball")) or details.get("technique", {}).get("name") == "Through Ball"


def is_open_kind(name: str) -> Flag:
    return both(defending.is_open_play, lambda event: kind(event) == name)


def is_defending(event: dict) -> bool:
    return (
        defending.is_open_tackle(event)
        or defending.is_interception(event)
        or defending.is_ball_recovery(event)
        or is_open_kind("Block")(event)
    )


def new_measures() -> dict[str, Measure]:
    final, opposition_half = from_x(FINAL_THIRD_X), from_x(HALFWAY_X)
    pressed_pass, final_pass = both(is_open_pass, is_pressed), both(is_open_pass, final)
    sided, sided_foot = both(is_receipt, has_side), both(is_footed, has_side)
    is_moving = lambda event: is_completed(event) or is_carry(event)
    is_backward = lambda event: abs(event["pass"]["angle"]) >= pi - FORWARD_ANGLE
    return {
        "receipt_share": share(is_receipt),
        "receipts_final_third": Measure(both(is_receipt, final), is_receipt),
        "receipts_opp_half": Measure(both(is_receipt, opposition_half), is_receipt),
        "receipts_centre_lane": Measure(is_central_receipt, is_receipt),
        "receipts_centre_full_back": Measure(is_central_full_back_receipt, is_full_back_receipt),
        "receipts_own_side_lane": Measure(both(sided, lambda e: lane_of(e["location"][1]) == own_side(e)), sided),
        "receipts_in_box": Measure(both(is_receipt, lambda e: in_box(e["location"])), is_receipt),
        "receipts_pressed": Measure(both(is_receipt, is_pressed), is_receipt),
        "pressed_actions_share": share(both(is_on_ball, is_pressed)),
        "pass_share": share(is_open_pass),
        "passes_forward": Measure(is_forward_pass, is_open_pass),
        "passes_backward": Measure(both(is_open_pass, is_backward), is_open_pass),
        "passes_long": Measure(is_long_pass, is_open_pass),
        "passes_high": Measure(both(is_open_pass, lambda e: e["pass"]["height"]["name"] == "High Pass"), is_open_pass),
        "passes_progressive": Measure(is_progressive_pass, is_open_pass),
        "pass_completion": Measure(is_completed, is_open_pass),
        "pass_mean_length": Measure(is_open_pass, is_open_pass, weight=lambda e: e["pass"]["length"]),
        "crosses_from_final_third": Measure(both(final_pass, lambda e: bool(e["pass"].get("cross"))), final_pass),
        "switches": Measure(both(is_open_pass, lambda e: bool(e["pass"].get("switch"))), is_open_pass),
        "through_balls": Measure(both(is_open_pass, is_through_ball), is_open_pass),
        "pressed_passes_forward": Measure(both(pressed_pass, is_forward_pass), pressed_pass),
        "pressed_passes_backward": Measure(both(pressed_pass, is_backward), pressed_pass),
        "pressed_passes_long": Measure(both(pressed_pass, is_long_pass), pressed_pass),
        "right_foot_passes": Measure(lambda e: foot_of(e) == FEET[1], is_footed),
        "outside_foot_passes": Measure(both(sided_foot, lambda e: foot_of(e).split()[0].lower() == own_side(e)), sided_foot),
        "carry_share": share(is_carry),
        "carry_mean_length": Measure(is_carry, is_carry, weight=move_length),
        "carries_progressive": Measure(is_progressive_carry, is_carry),
        "carries_final_third": Measure(both(is_carry, lambda e: e["location"][0] < FINAL_THIRD_X <= end_of(e)[0]), is_carry),
        "carries_per_receipt_xt": Measure(is_carry, is_carry, weight=xt_gain),
        "xt_pass_share": share(is_completed, xt_gain),
        "xt_carry_share": share(is_carry, xt_gain),
        "xt_share": share(is_moving, xt_gain),
        "xt_per_pass": Measure(is_completed, is_completed, weight=xt_gain),
        "bad_touches": Measure(is_bad_touch, lambda e: is_receipt(e) or is_bad_touch(e)),
        "bad_touch_share": share(is_bad_touch),
        "fouls_won_share": share(is_open_kind("Foul Won")),
        "shots_from_outside_box": Measure(both(threat.is_shot, lambda e: not in_box(e["location"])), threat.is_shot),
        "shots_headed": Measure(both(threat.is_shot, lambda e: e["shot"]["body_part"]["name"] == "Head"), threat.is_shot),
        "shot_distance": Measure(threat.is_shot, threat.is_shot, weight=goal_distance),
        "aerial_share": share(defending.is_aerial),
        "clearance_share": share(is_open_kind("Clearance")),
        "block_share": share(is_open_kind("Block")),
        "tackle_share": share(defending.is_open_tackle),
        "pressures_opp_half": Measure(both(defending.is_pressure, opposition_half), defending.is_pressure),
        "pressures_final_third": Measure(both(defending.is_pressure, final), defending.is_pressure),
        "defending_opp_half": Measure(both(is_defending, opposition_half), is_defending),
    }


def earlier_tables(matches: list[Match]) -> dict[str, pd.DataFrame]:
    lookups = threat.Lookups(matches)
    values = threat.measure_values(matches, lookups)
    specs = threat.metric_specs(lookups) + [threat.measure_spec(name, values[name]) for name in threat.CONTEXT_METRICS]
    frames = defending.frame_events(matches)
    tables = {spec[0]: threat.build_per_match(matches, spec) for spec in specs}
    for metric in connections.metrics_of(connections.receipt_index(matches)):
        tables[metric.name] = metric.build(matches, REGULAR_PERIODS)
    for metric in defending.build_metrics(matches):
        tables[metric.name] = defending.metric_per_match(matches, metric, REGULAR_PERIODS)
    for name, (column, _) in defending.FRAME_METRICS.items():
        tables[name] = defending.frame_per_match(matches, frames, column, 0.0, REGULAR_PERIODS)
    for metric in pressure_target.METRICS:
        tables[metric.name] = pressure_target.ratio(matches, metric)
    return tables


def measure_tables(matches: list[Match]) -> pd.DataFrame:
    tables = earlier_tables(matches)
    for name, measure in new_measures().items():
        tables[name] = per_match_ratio(matches, measure.numerator, measure.denominator, measure.own, measure.weight)
    return pd.concat([table.assign(metric=name) for name, table in tables.items()], ignore_index=True)


def appearance_table(matches: list[Match], groups: pd.Series) -> pd.DataFrame:
    intervals = interval_table(matches)
    intervals = intervals[intervals["period"].isin(REGULAR_PERIODS)].assign(fine=lambda t: t["position"].map(fine_group))
    keys = ["match_id", *KEYS]
    played = intervals.groupby([*keys, "fine"])["minutes"].sum().reset_index()
    played = order_by_minutes(played, [*keys, "fine"])
    played = played.drop_duplicates(keys, keep="last").reset_index(drop=True)
    started = pd.MultiIndex.from_frame(start_table(matches)[keys])
    played["started"] = pd.MultiIndex.from_frame(played[keys]).isin(started)
    played["main_group"] = pd.MultiIndex.from_frame(played[KEYS]).map(groups)
    return played


def cube(rows: pd.DataFrame, appearances: pd.DataFrame, metrics: list[str], column: str) -> np.ndarray:
    keys = ["match_id", *KEYS]
    wide = rows.pivot_table(index=keys, columns="metric", values=column, aggfunc="sum")
    return wide.reindex(index=pd.MultiIndex.from_frame(appearances[keys]), columns=metrics).fillna(0).to_numpy(float)


def scores_of(numerators: np.ndarray, denominators: np.ndarray, quartiles: np.ndarray) -> np.ndarray:
    low, median, high = quartiles
    spread = np.where(high > low, high - low, np.nan)
    with np.errstate(all="ignore"):
        total, attempts = numerators.sum(1), denominators.sum(1)
        value = total / attempts
        without = (total[:, None] - numerators) / (attempts[:, None] - denominators)
        without = np.where(denominators > 0, without, value[:, None])
        side = np.sign(value - median)
        weakest = np.nan_to_num(np.min((without - median) / spread * side[:, None], axis=1), nan=0.0)
    usable = ((denominators > 0).sum(1) >= 2) & (attempts > 0) & ~np.isnan(spread)
    return np.nan_to_num(np.where(usable, np.maximum(weakest, 0) * side, 0.0))


def tail_chance(ordered: np.ndarray, score: np.ndarray, own: bool = False) -> np.ndarray:
    above = len(ordered) - np.searchsorted(ordered, score - 1e-12, side="left")
    below = np.searchsorted(ordered, score + 1e-12, side="right")
    tail = np.where(score > 0, above, below) + (0 if own else 1)
    return np.where(score == 0, 1.0, np.minimum(1.0, 2 * tail / (len(ordered) + 1)))


def invented_matches(appearances: pd.DataFrame, group: str, starts: int, substitute: int, random: np.random.Generator) -> np.ndarray:
    picks = []
    for started, count in ((True, starts), (False, substitute)):
        pool = np.flatnonzero((appearances["team"] != TEAM) & (appearances["fine"] == group) & (appearances["started"] == started))
        if count:
            picks.append(random.choice(pool, size=(DRAWS, count)))
    return np.concatenate(picks, axis=1)


def measure_chances(
    numerators: np.ndarray, denominators: np.ndarray, quartiles: np.ndarray, invented: np.ndarray, score: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    parts = np.array_split(invented, CHUNKS)

    def fill(columns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        chances, lowest = np.ones(len(columns)), np.ones(len(invented))
        for place, column in enumerate(columns):
            one = [column]
            above, below, middle = numerators[:, one], denominators[:, one], quartiles[:, one]
            scores = np.concatenate([scores_of(above[part], below[part], middle)[:, 0] for part in parts])
            ordered = np.sort(scores)
            chances[place] = tail_chance(ordered, score[one])[0]
            np.minimum(lowest, tail_chance(ordered, scores, own=True), out=lowest)
        return chances, lowest

    with ThreadPoolExecutor(WORKERS) as pool:
        chances, lowest = zip(*pool.map(fill, np.array_split(np.arange(len(score)), WORKERS)))
    return np.concatenate(chances), np.minimum.reduce(lowest)


def chance_table(matches: list[Match]) -> pd.DataFrame:
    players, groups = player_minutes(matches), main_groups(matches)
    least = minimum_minutes(players)
    minutes = players.set_index(KEYS)["minutes_regular"]
    rows = measure_tables(matches)
    metrics = list(rows["metric"].unique())
    appearances = appearance_table(matches, groups)
    numerators, denominators = (cube(rows, appearances, metrics, column) for column in ("numerator", "denominator"))
    index_of = appearances.groupby(KEYS).indices
    del matches, rows
    squad = minutes[TEAM].rename("minutes").reset_index()
    eleven = order_by_minutes(squad, ["player"], ascending=False)["player"].head(ELEVEN)
    names, random, tables = display_names(), np.random.default_rng(SEED), []
    for player in eleven:
        own = index_of[(TEAM, player)]
        group = groups[(TEAM, player)]
        peers = [key for key in index_of if key[0] != TEAM and minutes[key] >= least and groups[key] == group]
        with np.errstate(all="ignore"):
            values = np.array([numerators[index_of[key]].sum(0) / denominators[index_of[key]].sum(0) for key in peers])
            value = numerators[own].sum(0) / denominators[own].sum(0)
        quartiles = np.nanquantile(values, QUARTILES, axis=0)
        started = int(appearances.loc[own, "started"].sum())
        invented = invented_matches(appearances, group, started, len(own) - started, random)
        score = scores_of(numerators[own][None], denominators[own][None], quartiles)[0]
        chance, lowest = measure_chances(numerators, denominators, quartiles, invented, score)
        best = np.sort(lowest)
        any_chance = (1 + np.searchsorted(best, chance + 1e-12, side="right")) / (1 + len(best))
        tables.append(
            pd.DataFrame(
                {
                    "player": names[player], "group": group, "peers": len(peers), "metric": metrics, "numerator": numerators[own].sum(0),
                    "denominator": denominators[own].sum(0), "value": value, "peer_median": quartiles[1], "score": score,
                    "p": chance, "p_any": any_chance, "measures": len(metrics), "passes": any_chance < CUT,
                }
            )
        )
    return pd.concat(tables, ignore_index=True)


def main() -> None:
    table = chance_table(load_comparison_matches())
    table.to_csv(PROCESSED_DIR / f"{PREFIX}_chance.csv", index=False)
    correction = f"p_any corrects for looking at all {len(table['metric'].unique())} measures within one player. It does not correct for looking at {ELEVEN} players."
    definitions = pd.DataFrame({**CHANCE_DEFINITIONS, "correction": correction}.items(), columns=["item", "definition"])
    definitions.to_csv(PROCESSED_DIR / f"{PREFIX}_chance_definitions.csv", index=False)
    page = pd.DataFrame([(fact.player, fact.metric) for fact in FACTS], columns=["player", "metric"])
    print(page.merge(table, on=["player", "metric"]).round(4).to_string(index=False))
    print(table[table["passes"]][["player", "metric", "numerator", "denominator", "p_any"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
