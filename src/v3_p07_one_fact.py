import numpy as np
import pandas as pd

import players_connections as connections
import players_pressure_target as pressure_target
import players_threat as threat
from build_up import PROCESSED_DIR
from england_positions import TEAM, display_names
from players_common import MIN_ATTEMPTS, REGULAR_PERIODS, Match, per_match_ratio, player_minutes, pooled_shares
from v3_p07_chance_check import new_measures
from v3_p07_players import ELEVEN, KEYS, PREFIX, load_comparison_matches, main_groups, minimum_minutes

FOOT = frozenset({"right_foot_passes", "outside_foot_passes"})
SHOTS = frozenset(
    {
        "shot_share", "np_xg_share", "np_xg_per_shot", "key_pass_share", "xg_assisted_share", "shot_involvement_share",
        "shot_defenders_in_triangle", "shots_from_outside_box", "shots_headed", "shot_distance",
    }
)
WITHOUT_BALL = frozenset(
    {
        "pressure_share", "pressure_regain_rate", "counterpressure_share", "dribbled_past_share",
        "tackle_vs_dribbled_past", "foul_share", "foul_out_of_possession_share", "aerial_win_rate", "aerial_share",
        "interception_share", "ball_recovery_share", "cover_teammates_10yd", "nearest_teammate_distance", "clearance_share", "block_share",
        "tackle_share", "pressures_opp_half", "pressures_final_third", "defending_opp_half",
    }
)
ONE_POSITION = {"Walker": frozenset({"receipts_centre_full_back"})}
SKIPS = {
    "foot": "which foot a player passes with is not used as a fact on the page",
    "shots": "shots and shots created are on page 6",
    "without_ball": "defending is on page 8",
    "few": f"fewer than {MIN_ATTEMPTS} cases",
    "position": "two of the seven matches were at centre-back, so only the full-back measure is used",
}
FACT_DEFINITIONS = {
    "choice": "For each of the eleven with most minutes: the measure with the lowest p_any of v3_p07_chance.csv after the skips. "
    "Ties: the larger denominator, then the larger score.",
    "skipped": "Measures with a lower p_any that were not used, with the reason.",
    **{f"skip {name}": reason for name, reason in SKIPS.items()},
    "passes": "p_any < 0.05: the player passes the chance test on this measure. Draws, seed and correction: see v3_p07_chance_definitions.csv.",
    "rank, peers": "As in v3_p07_definitions.csv. 1 is the highest value.",
    "passes_forward, passes_long, passes_progressive": "See v3_p07_definitions.csv.",
    "carry_mean_length": "Mean straight-line length of the carries, in yards. The numerator is the sum of yards.",
    "receipts_final_third": "Receipts from x = 80, out of all the player's receipts in open play.",
    "receipts_centre_lane, receipts_centre_full_back": "Receipts in the central third of the pitch width. The second, only at full-back.",
    "own_third_pass_share": "Share of the team's open-play passes from its own third while the player is on the pitch.",
    "dribble_share": "Share of the team's open-play dribbles, won or lost, while the player is on the pitch.",
    "box_entry_share": "Share of the team's open-play box entries while the player is on the pitch: completed passes and carries that start "
    "outside the box and end inside it.",
    "between_lines_receipt_rate": "Receipts between the lines, out of the receipts of that zone with a usable 360 frame.",
}


def skip_reason(row: pd.Series) -> str | None:
    if row["metric"] in FOOT:
        return "foot"
    if row["metric"] in SHOTS:
        return "shots"
    if row["metric"] in WITHOUT_BALL:
        return "without_ball"
    if row["denominator"] < MIN_ATTEMPTS:
        return "few"
    if row["player"] in ONE_POSITION and row["metric"] not in ONE_POSITION[row["player"]]:
        return "position"
    return None


def choose(chance: pd.DataFrame) -> pd.DataFrame:
    unknown = (FOOT | SHOTS | WITHOUT_BALL) - set(chance["metric"])
    if unknown:
        raise ValueError(f"Not in the chance table: {sorted(unknown)}")
    rows = []
    for _, table in chance.groupby("player", sort=False):
        table = table.assign(skip=[skip_reason(row) for _, row in table.iterrows()], size=table["score"].abs())
        ordered = table.sort_values(["p_any", "denominator", "size", "metric"], ascending=[True, False, False, True], kind="stable")
        best = ordered[ordered["skip"].isna()].iloc[0]
        lower = ordered[ordered["skip"].notna() & (ordered["p_any"] < best["p_any"])]
        skipped = "; ".join(f"{row['metric']} ({row['p_any']:.3f}): {SKIPS[row['skip']]}" for _, row in lower.iterrows())
        rows.append({**best.drop(["skip", "size"]), "skipped": skipped})
    return pd.DataFrame(rows)


def per_match_tables(matches: list[Match], metrics: set[str]) -> dict[str, pd.DataFrame]:
    tables = {
        name: per_match_ratio(matches, measure.numerator, measure.denominator, measure.own, measure.weight)
        for name, measure in new_measures().items()
        if name in metrics
    }
    for spec in threat.metric_specs(threat.Lookups(matches)):
        if spec[0] in metrics:
            tables[spec[0]] = threat.build_per_match(matches, spec)
    for metric in connections.metrics_of(connections.receipt_index(matches)):
        if metric.name in metrics:
            tables[metric.name] = metric.build(matches, REGULAR_PERIODS)
    for metric in pressure_target.METRICS:
        if metric.name in metrics:
            tables[metric.name] = pressure_target.ratio(matches, metric)
    return tables


def fact_tables(matches: list[Match], chosen: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    players, groups, names = player_minutes(matches), main_groups(matches), display_names()
    full_names = {short: full for full, short in names.items()}
    least = minimum_minutes(players)
    tables = per_match_tables(matches, set(chosen["metric"]))
    facts, peers = [], []
    for _, row in chosen.iterrows():
        per_match = tables[row["metric"]]
        values = pooled_shares(per_match).merge(players[[*KEYS, "minutes_regular"]], on=KEYS)
        values["group"] = pd.MultiIndex.from_frame(values[KEYS]).map(groups)
        is_own = (values["team"] == TEAM) & (values["player"] == full_names[row["player"]])
        own = values[is_own].iloc[0]
        rest = values[
            (values["team"] != TEAM) & (values["group"] == own["group"]) & (values["minutes_regular"] >= least) & values["value"].notna()
        ]
        median = rest["value"].median()
        if not np.allclose([own["value"], own["denominator"], median], [row["value"], row["denominator"], row["peer_median"]]):
            raise ValueError(f"{row['player']}, {row['metric']}: the chance table and the peers disagree")
        games = per_match[(per_match["team"] == TEAM) & (per_match["player"] == own["player"]) & (per_match["denominator"] > 0)]
        same = np.sign(games["numerator"] / games["denominator"] - median) == np.sign(own["value"] - median)
        facts.append(
            {
                "player": row["player"], "group": row["group"], "minutes": own["minutes_regular"], "metric": row["metric"],
                "numerator": own["numerator"], "denominator": own["denominator"], "value": own["value"], "peer_median": median,
                "rank": int((rest["value"] > own["value"]).sum()) + 1, "of": len(rest) + 1, "same_side": int(same.sum()),
                "matches": len(games), "p_any": row["p_any"], "passes": row["passes"], "measures": row["measures"],
                "min_minutes": least, "skipped": row["skipped"],
            }
        )
        peers.append(pd.concat([rest, own.to_frame().T]).assign(metric=row["metric"], england_player=row["player"]))
    columns = ["england_player", "metric", "group", *KEYS, "minutes_regular", "numerator", "denominator", "value"]
    return pd.DataFrame(facts), pd.concat(peers, ignore_index=True)[columns]


def main() -> None:
    chance = pd.read_csv(PROCESSED_DIR / f"{PREFIX}_chance.csv")
    chosen = choose(chance)
    if len(chosen) != ELEVEN:
        raise ValueError(f"{len(chosen)} players, {ELEVEN} expected")
    matches = load_comparison_matches()
    facts, peers = fact_tables(matches, chosen)
    definitions = pd.DataFrame(FACT_DEFINITIONS.items(), columns=["item", "definition"])
    for name, table in {"one_fact": facts, "one_fact_peers": peers, "one_fact_definitions": definitions}.items():
        table.to_csv(PROCESSED_DIR / f"{PREFIX}_{name}.csv", index=False)
    print(facts.drop(columns=["skipped", "min_minutes", "measures"]).round(3).to_string(index=False))
    print(facts[["player", "skipped"]].to_string(index=False))


if __name__ == "__main__":
    main()
