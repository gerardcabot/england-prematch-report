import pandas as pd

from attacking_transition import (
    FIRST_DECISION_SECONDS,
    MAIN_WINDOW,
    RECOVERIES_FILE,
    RECOVERY_THIRDS,
)
from build_up import FINAL_THIRD_X, OWN_THIRD_X, PROCESSED_DIR
from england_positions import TEAM
from labels import Label, label_metric
from labels_inputs import Finding, evidence_for
from possession_style import DURATION_EDGES
from report_data import label_row

SUMMARY_FILE = PROCESSED_DIR / "v3_p04_regain_summary.csv"
TEAMS_FILE = PROCESSED_DIR / "v3_p04_regain_teams.csv"
MATCHES_FILE = PROCESSED_DIR / "v3_p04_regain_matches.csv"
DEFINITIONS_FILE = PROCESSED_DIR / "v3_p04_regain_definitions.csv"

ALL_TEAMS = 24
OUTSIDE_FINAL = "own_and_middle"
REACH = f"reach_final_third_{MAIN_WINDOW}s"
LONG_POSSESSIONS = "possessions_45_plus_seconds"
CATALOGUE_METRIC = "ball_wins_reach_final_third"
MATCH_KEY = ["third", "metric", "team", "opponent", "match_id"]
DEFINITIONS = {
    "scope": "Euro 2024, periods 1 and 2 (normal time). Source: attacking_transition_recoveries.csv, the table behind ball_wins_reach_final_third on page 3.",
    "ball win": "Start of a possession when the previous possession in the match belonged to the opponent and the ball is in play: no corner, free kick, throw-in, goal kick, "
    "kick-off or drop ball. A goalkeeper who collects the ball in play counts (play pattern From Keeper). As on page 3, one England case in the middle third (Serbia) follows a drop ball; without it: 28 of 78.",
    "third": f"Where the first located on-ball event of the new possession happens: own x < {OWN_THIRD_X:.0f}, middle x < {FINAL_THIRD_X:.0f}, final x >= {FINAL_THIRD_X:.0f} (pitch of 120).",
    OUTSIDE_FINAL: "Own and middle together: the same measure as page 3 (ball_wins_reach_final_third in report_labels.csv). The script stops if they differ.",
    REACH: f"Ball wins after which, in the same possession, a completed pass or a carry that starts within {MAIN_WINDOW} seconds of live play ends at x >= {FINAL_THIRD_X:.0f} "
    f"(the ball can arrive after the {MAIN_WINDOW} seconds), or a receipt, a shot or a completed dribble happens there within that time. "
    "In the final third it is nearly always true by definition, so the page does not print it.",
    "shot_possession": "Ball wins with a non-penalty shot later in the same possession.",
    "first_pass_forward": f"First passes within 45 degrees of straight ahead, over ball wins with a pass within {FIRST_DECISION_SECONDS:.0f} seconds.",
    LONG_POSSESSIONS: f"Possessions with {DURATION_EDGES[-1]:.0f} or more seconds of live play, over all possessions.",
    "median, q1, q3": "Quartiles of the other teams, without their matches against England. Teams without cases are left out.",
    "rank": "1 is the highest value.",
    "rule_result": "Result of the three filters in src/labels.py. Not in report_labels.csv. The split by third was chosen after seeing the data.",
    "matches_same_side": "England matches on the same side of the median as the England total.",
}


def match_counts() -> pd.DataFrame:
    wins = pd.read_csv(RECOVERIES_FILE)
    wins = wins[~wins["extra_time"]]
    forward = (wins["first_pass_direction"] == "forward").where(wins["first_pass_direction"].notna())
    flags = wins.assign(first_pass_forward=forward)[["start_third", "team", "opponent", "match_id", REACH, "shot_possession", "first_pass_forward"]]
    outside = flags[flags["start_third"] != "final"].assign(start_third=OUTSIDE_FINAL)
    long = pd.concat([flags, outside]).rename(columns={"start_third": "third"}).melt(
        ["third", "team", "opponent", "match_id"], var_name="metric", value_name="flag"
    )
    long = long.dropna(subset="flag").assign(flag=lambda rows: rows["flag"].astype(float))
    return long.groupby(MATCH_KEY)["flag"].agg(total="sum", n="size").astype(float).reset_index()


def summary_row(label: Label, teams: pd.Series, total: float) -> dict:
    return {
        "total": round(total), "n": int(label.n), "value": label.value, "q1": label.q1, "median": label.median, "q3": label.q3,
        "rank": int((teams > label.value).sum()) + 1, "teams": len(teams) + 1, "matches_same_side": label.matches_same_side,
        "matches": label.matches_with_cases, "leave_one_out_low": label.leave_one_out_low, "leave_one_out_high": label.leave_one_out_high,
        "n_min": label.n_min, "different": label.gate_1_different, "survives_any_match": label.gate_2_any_match_removed,
        "enough_cases": label.gate_3_enough_cases, "rule_result": label.label,
    }


def judge(own: pd.DataFrame, others: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    sums = others[others["n"] > 0].groupby("unit")[["total", "n"]].sum()
    values = sums["total"] / sums["n"]
    row = summary_row(label_metric(own, others), values, own["total"].sum())
    teams = pd.concat([values, pd.Series({TEAM: row["value"]})]).rename_axis("team").reset_index(name="value")
    return row, teams


def tables(counts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, teams = [], []
    for third in (*RECOVERY_THIRDS, OUTSIDE_FINAL):
        for metric in counts["metric"].unique():
            cell = counts[(counts["third"] == third) & (counts["metric"] == metric)]
            own = cell[cell["team"] == TEAM]
            others = cell[(cell["team"] != TEAM) & (cell["opponent"] != TEAM)]
            row, values = judge(own.assign(unit=own["opponent"]), others.assign(unit=others["team"]))
            rows.append({"third": third, "metric": metric, **row})
            teams.append(values.assign(third=third, metric=metric))
    evidence = evidence_for(Finding(LONG_POSSESSIONS, LONG_POSSESSIONS, "team", "possession_style", "share_duration_very_long"))
    row, values = judge(evidence.matches, evidence.others)
    rows.append({"third": "all", "metric": LONG_POSSESSIONS, **row})
    teams.append(values.assign(third="all", metric=LONG_POSSESSIONS))
    return pd.DataFrame(rows), pd.concat(teams, ignore_index=True)[["third", "metric", "team", "value"]]


def check_catalogue(summary: pd.DataFrame) -> None:
    row = summary[(summary["third"] == OUTSIDE_FINAL) & (summary["metric"] == REACH)].iloc[0]
    catalogue = label_row(CATALOGUE_METRIC)
    for name in ("value", "n", "median", "matches_same_side"):
        if abs(row[name] - catalogue[name]) > 1e-9:
            raise ValueError(f"{name}: own and middle thirds give {row[name]}, page 3 has {catalogue[name]}")
    if row["teams"] != ALL_TEAMS:
        raise ValueError(f"{row['teams']} teams instead of {ALL_TEAMS}")


def main() -> None:
    counts = match_counts()
    summary, teams = tables(counts)
    check_catalogue(summary)
    outputs = {
        SUMMARY_FILE: summary,
        TEAMS_FILE: teams,
        MATCHES_FILE: counts[counts["team"] == TEAM],
        DEFINITIONS_FILE: pd.DataFrame(DEFINITIONS.items(), columns=["item", "definition"]),
    }
    for path, table in outputs.items():
        table.to_csv(path, index=False)
        print(f"{path.name}: {len(table)} rows")


if __name__ == "__main__":
    main()
