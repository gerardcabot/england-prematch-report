from itertools import combinations

import numpy as np
import pandas as pd

import defensive_block as db
from build_up import METRES_PER_YARD, PROCESSED_DIR, load_match, match_teams
from download_data import all_match_ids
from england_positions import TEAM
from labels import Label, label_metric
from labels_inputs import NEW_FINDINGS, REPORT_FINDINGS, evidence_for
from players_common import MIN_MINUTES
from possession_style import REGULAR_PERIODS

PITCH_LENGTH, PITCH_WIDTH = 120.0, 80.0
THIRDS = ("own", "middle", "high")
SCHEMES = {"thirds": (3, 1), "thirds_by_lane": (3, 3), "grid_6x4": (6, 4)}
LABELLED_METRICS = ("short_build_ups_challenged", "tackles_v_dribbled_past")
HEIGHT = "defending_height_m"
PLAYER_PATTERNS_OUT = ("From Corner", "From Free Kick", "Other")
MATCH_KEY = ["match_id", "team", "opponent"]
FILE_PREFIX = "v3_p08"

DEFINITIONS = {
    "scope": "Euro 2024, periods 1 and 2 (normal time). Reference: the other 23 teams, without their matches against England.",
    "pressure": "StatsBomb Pressure event while the opponent has possession. Opponent corners and free kicks left out. "
    "617 England cases, the same rule as pressure_share_* in src/defensive_pressing.py.",
    "third": "Thirds of the pitch from the defending team's view: own (x < 40), middle (40 <= x < 80), high (x >= 80).",
    "value (thirds)": "Pressures in that third divided by all pressures of the team.",
    "noise": "For each zoning: England's share per zone minus the mean of the other 23 teams, in two groups of matches (all 35 splits of 3 and 4 matches). "
    "median_correlation is the median Pearson correlation between the two groups; near 1 the map repeats, near 0 it is noise.",
    "defending_height_m": "Mean distance in metres from the team's own goal line of its pressures, interceptions, tackles and non-offensive fouls. "
    "Opponent corners and free kicks left out. It is not the height of the back line.",
    "short_build_ups_challenged, tackles_v_dribbled_past": "Same cases as the metrics of that name in report_labels.csv.",
    "players": "value: the player's pressures divided by England's pressures while the player is on the pitch (pressure_share in "
    "players_defending_evaluated.csv; corners, free kicks and drop balls of both teams left out, pressures with England in possession kept). "
    f"median: players of the other 23 teams with the same position group and {MIN_MINUTES} or more normal-time minutes. "
    "Their match against England is left out of their values, minutes, starts and position group. own, middle, high: the player's pressures by third.",
    "rule_result": "Result of the rule in src/labels.py for metrics that are not in report_labels.csv. For information: it is not printed on the page.",
    "median, rank": "Median of the other 23 teams. Rank 1 is the highest value of the 24 teams.",
}


def action_table() -> pd.DataFrame:
    rows = []
    for match_id in all_match_ids():
        home, away = match_teams()[match_id]
        opponent_of = {home: away, away: home}
        for event in load_match(match_id):
            if event["period"] not in REGULAR_PERIODS or "location" not in event or not db.is_main_action(event):
                continue
            team = event["team"]["name"]
            if db.is_set_piece_against(event, team):
                continue
            pressure = event["type"]["name"] == "Pressure" and event["possession_team"]["name"] != team
            x, y = event["location"][:2]
            rows.append((match_id, team, opponent_of[team], event["id"], pressure, x, y))
    return pd.DataFrame(rows, columns=[*MATCH_KEY, "event_id", "pressure", "x", "y"])


def zone_index(values: pd.Series, size: float, parts: int) -> pd.Series:
    return (values / size * parts).astype(int).clip(0, parts - 1)


def zone_counts(pressures: pd.DataFrame, scheme: str) -> pd.DataFrame:
    columns, rows = SCHEMES[scheme]
    zone = zone_index(pressures["x"], PITCH_LENGTH, columns) * rows + zone_index(pressures["y"], PITCH_WIDTH, rows)
    counts = pressures.assign(zone=zone).pivot_table(index=MATCH_KEY, columns="zone", values="event_id", aggfunc="count", fill_value=0)
    return counts.reindex(columns=range(columns * rows), fill_value=0)


def reference_only(table: pd.DataFrame) -> pd.DataFrame:
    return table[(table["team"] != TEAM) & (table["opponent"] != TEAM)]


def noise_row(pressures: pd.DataFrame, scheme: str) -> dict:
    counts = zone_counts(pressures, scheme).reset_index("opponent")
    zones = [column for column in counts.columns if column != "opponent"]
    others = reference_only(counts.reset_index())
    sums = others.groupby("team")[zones].sum()
    reference = sums.div(sums.sum(axis=1), axis=0).mean()
    own = counts.xs(TEAM, level="team")[zones]
    correlations = []
    for chosen in combinations(own.index, len(own) // 2):
        first, second = (own[own.index.isin(chosen) == inside].sum() for inside in (True, False))
        gaps = [half / half.sum() - reference for half in (first, second)]
        correlations.append(float(np.corrcoef(*gaps)[0, 1]))
    return {
        "scheme": scheme, "zones": len(zones), "splits": len(correlations), "median_correlation": float(np.median(correlations)),
        "lowest": min(correlations), "highest": max(correlations), "fewest_england_cases_in_a_zone": int(own.sum().min()),
    }


def summary_row(metric: str, matches: pd.DataFrame) -> tuple[dict, pd.DataFrame, Label]:
    others = reference_only(matches)
    own = matches[matches["team"] == TEAM]
    label = label_metric(own.assign(unit=own["opponent"]), others.assign(unit=others["team"]))
    teams = pd.concat([own, others]).groupby("team")[["total", "n"]].sum()
    teams = teams.assign(value=teams["total"] / teams["n"], metric=metric).reset_index()
    england = teams[teams["team"] == TEAM].iloc[0]
    row = {
        "metric": metric, "value": england["value"], "total": england["total"], "n": england["n"], "q1": label.q1, "median": label.median,
        "q3": label.q3, "rank": int((teams["value"] > england["value"]).sum()) + 1, "teams": len(teams),
        "matches_same_side": label.matches_same_side, "matches": label.matches_with_cases, "rule_result": label.label,
    }
    return row, teams, label


def per_match(rows: pd.DataFrame, total: pd.Series) -> pd.DataFrame:
    return rows[MATCH_KEY].assign(total=total.astype(float), n=1.0).groupby(MATCH_KEY, as_index=False)[["total", "n"]].sum()


def labelled_tables() -> dict[str, pd.DataFrame]:
    tables = {}
    for finding in (*REPORT_FINDINGS, *NEW_FINDINGS):
        if finding.metric not in LABELLED_METRICS:
            continue
        evidence = evidence_for(finding)
        tables[finding.metric] = pd.concat([evidence.matches, evidence.others]).rename(columns={"unit": "team"})
    return tables


def player_pressures() -> pd.DataFrame:
    england_matches = [match_id for match_id in all_match_ids() if TEAM in match_teams()[match_id]]
    rows = [
        (event["player"]["name"], THIRDS[min(int(event["location"][0] / PITCH_LENGTH * len(THIRDS)), len(THIRDS) - 1)])
        for match_id in england_matches
        for event in load_match(match_id)
        if event["type"]["name"] == "Pressure" and event["team"]["name"] == TEAM and event["period"] in REGULAR_PERIODS
        and event["play_pattern"]["name"] not in PLAYER_PATTERNS_OUT
    ]
    counts = pd.DataFrame(rows, columns=["player", "third"]).value_counts().unstack(fill_value=0).reindex(columns=list(THIRDS), fill_value=0)
    counts["pressures"] = counts.sum(axis=1)
    evaluated = pd.read_csv(PROCESSED_DIR / "players_defending_evaluated.csv")
    shares = evaluated[(evaluated["metric"] == "pressure_share") & (evaluated["group"] != "goalkeeper")]
    table = shares[["player", "group", "minutes_regular", "numerator", "denominator", "value", "median"]].merge(counts.reset_index(), on="player")
    if len(table) != len(shares) or not (table["pressures"] == table["numerator"]).all():
        raise ValueError("The pressures per player differ from players_defending_evaluated.csv")
    return table.sort_values("value", ascending=False)


def export() -> dict[str, pd.DataFrame]:
    actions = action_table()
    pressures = actions[actions["pressure"]]
    third = zone_index(pressures["x"], PITCH_LENGTH, len(THIRDS)).map(dict(enumerate(THIRDS)))
    tables = {f"pressures_{name}": per_match(pressures, third == name) for name in THIRDS}
    tables[HEIGHT] = per_match(actions, actions["x"] * METRES_PER_YARD)
    tables |= labelled_tables()
    rows, teams = zip(*(summary_row(metric, table)[:2] for metric, table in tables.items()))
    own = pd.concat([table[table["team"] == TEAM].assign(metric=metric) for metric, table in tables.items()])
    outputs = {
        "summary": pd.DataFrame(rows),
        "teams": pd.concat(teams, ignore_index=True),
        "england_matches": own.assign(value=own["total"] / own["n"]),
        "pressure_locations": pressures[pressures["team"] == TEAM].assign(third=third)[["match_id", "opponent", "event_id", "x", "y", "third"]],
        "noise": pd.DataFrame([noise_row(pressures, scheme) for scheme in SCHEMES]),
        "players": player_pressures(),
        "definitions": pd.DataFrame(DEFINITIONS.items(), columns=["item", "definition"]),
    }
    for name, table in outputs.items():
        table.to_csv(PROCESSED_DIR / f"{FILE_PREFIX}_{name}.csv", index=False)
    return outputs


if __name__ == "__main__":
    for name, table in export().items():
        if name in ("summary", "noise", "players"):
            print(table.to_string())
