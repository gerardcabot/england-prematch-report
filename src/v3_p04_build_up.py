import pandas as pd

from build_up import LANE_EDGES, PROCESSED_DIR
from england_positions import TEAM
from goalkeeper import keeper_passes, regular_keepers
from labels import label_metric
from labels_inputs import Finding, evidence_for
from players_common import MIN_ATTEMPTS
from possession_style import DURATION_EDGES
from rivals_pressing import HIGH_TURNOVER_METRES

TEAMS_FILE = PROCESSED_DIR / "v3_p04_teams.csv"
SUMMARY_FILE = PROCESSED_DIR / "v3_p04_summary.csv"
GROUPS_FILE = PROCESSED_DIR / "v3_p04_pickford_groups.csv"
OUTCOMES_FILE = PROCESSED_DIR / "v3_p04_press_outcomes.csv"
PICKFORD_RULE_FILE = PROCESSED_DIR / "v3_p04_pickford_rule.csv"
DEFINITIONS_FILE = PROCESSED_DIR / "v3_p04_definitions.csv"

GROUP_KEY = ["pressed", "long", "end_lane_england_view"]
QUARTILES = {"q1": 0.25, "median": 0.5, "q3": 0.75}
METRICS = {
    "forward_passes": ("possession_style", "share_direction_forward"),
    "possessions_10_plus_passes": ("possession_style", "share_pass_band_10_plus"),
    "possessions_45_plus_seconds": ("possession_style", "share_duration_very_long"),
    "ball_wins_reach_final_third": ("attacking_transition", "reach_final_third_15s"),
    "reach_final_third_pressed": ("reach_from_own_end", "pressed"),
    "reach_final_third_not_pressed": ("reach_from_own_end", "free"),
}
DEFINITIONS = {
    "scope": "Euro 2024, periods 1 and 2 (normal time). Reference: the other 23 teams, without their matches against England. Same source tables as report_labels.csv.",
    "forward_passes": "Passes within 45 degrees of straight ahead, over all passes.",
    "possessions_10_plus_passes": "Possessions with 10 or more passes, over all possessions.",
    "possessions_45_plus_seconds": f"Possessions with {DURATION_EDGES[-1]:.0f} or more seconds of live play, over all possessions. Not in the label catalogue.",
    "ball_wins_reach_final_third": "Ball wins in open play, outside the final third, after which a completed pass or a carry that starts within 15 seconds of live play ends in the final third, or a receipt, a shot or a completed dribble happens there within that time.",
    "reach_final_third_pressed": f"Possessions with an opponent pressure within {HIGH_TURNOVER_METRES:.0f} m of the own goal, before the final third, that later reach the final third. No corners or free kicks.",
    "reach_final_third_not_pressed": "The same for possessions from the same zone without such a pressure.",
    "pickford_groups": "Pickford's passes with his feet in open play, in fixed groups: long or short (Wyscout) by lane where the pass ends. No clustering and no seed. "
    f"Lanes: equal thirds of the width, cuts at y = {LANE_EDGES[0]:.1f} and {LANE_EDGES[1]:.1f}. Not the 18-yard wings of page 5.",
    "mean start and end": "Mean coordinates of the passes of the group: the thick arrow.",
    "top_targets": "Player with most passes of the group aimed at them, completed or not. All of them, in alphabetical order, if tied. top_target_passes: passes to each.",
    "pickford_rule": "Result of the rule in src/labels.py for the share of long passes, by pressure. Reference: the regular goalkeepers of the other 23 teams, "
    f"without their matches against England, as in goalkeeper_summary.csv but without its minimum of {MIN_ATTEMPTS} passes. Not in report_labels.csv ; the page prints the less certain note unless the result is SOLID.",
    "england_shot": "High-pressed England possessions with a non-penalty shot after the first high pressure.",
    "rival_shot_next": "High-pressed England possessions after which the opponent has the next possession, in the same half, and takes a non-penalty shot.",
    "rival_goal_next": "The same with a goal.",
    "median, q1, q3": "Quartiles of the team values of the other 23 teams.",
    "rank": "1 is the highest value of the 24 teams.",
}


def team_table() -> pd.DataFrame:
    frames = []
    for metric, (source, field) in METRICS.items():
        evidence = evidence_for(Finding(metric, metric, "team", source, field))
        rows = pd.concat([evidence.matches, evidence.others])
        sums = rows.groupby("unit")[["total", "n"]].sum().rename_axis("team").reset_index()
        frames.append(sums.assign(metric=metric, value=sums["total"] / sums["n"]))
    return pd.concat(frames, ignore_index=True)[["metric", "team", "total", "n", "value"]]


def summary_table(teams: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric, cell in teams.groupby("metric", sort=False):
        own = cell[cell["team"] == TEAM].iloc[0]
        others = cell.loc[cell["team"] != TEAM, "value"]
        rows.append(
            {
                "metric": metric, "total": own["total"], "n": own["n"], "value": own["value"],
                **{name: others.quantile(quantile) for name, quantile in QUARTILES.items()},
                "rank": int((others > own["value"]).sum()) + 1, "teams": len(others) + 1,
            }
        )
    return pd.DataFrame(rows)


def pickford_groups(passes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, group in passes.groupby(GROUP_KEY):
        targets = group["target"].value_counts()
        top = sorted(targets.index[targets == targets.max()])
        rows.append(
            {
                **dict(zip(GROUP_KEY, key)), "passes": len(group), "n": int((passes["pressed"] == key[0]).sum()),
                **group[["x", "y", "end_x", "end_y"]].mean().to_dict(),
                "top_targets": ", ".join(top), "top_target_passes": int(targets.max()),
            }
        )
    return pd.DataFrame(rows)


def pickford_rule() -> pd.DataFrame:
    passes = keeper_passes().merge(regular_keepers()[["team", "player"]], on=["team", "player"])
    counts = passes.groupby(["pressed", "team", "opponent", "match_id"])["long"].agg(total="sum", n="size").astype(float).reset_index()
    rows = []
    for pressed, part in counts.groupby("pressed"):
        own = part[part["team"] == TEAM]
        others = part[(part["team"] != TEAM) & (part["opponent"] != TEAM)]
        label = label_metric(own.assign(unit=own["opponent"]), others.assign(unit=others["team"]))
        rows.append(
            {
                "metric": "long_when_pressed" if pressed else "long_when_not_pressed", "value": label.value, "n": label.n,
                "q1": label.q1, "median": label.median, "q3": label.q3, "goalkeepers": others["team"].nunique(),
                "matches_same_side": label.matches_same_side, "matches": label.matches_with_cases, "rule_result": label.label,
            }
        )
    return pd.DataFrame(rows)


def press_outcomes(possessions: pd.DataFrame) -> pd.DataFrame:
    counts = {
        "england_shot": possessions["shot"].sum(),
        "rival_shot_next": possessions["opponent_shot_next"].sum(),
        "rival_goal_next": (possessions["opponent_goals_next"] > 0).sum(),
    }
    return pd.DataFrame([{"outcome": name, "count": int(count), "n": len(possessions)} for name, count in counts.items()])


def main() -> None:
    teams = team_table()
    outputs = {
        TEAMS_FILE: teams,
        SUMMARY_FILE: summary_table(teams),
        GROUPS_FILE: pickford_groups(pd.read_csv(PROCESSED_DIR / "goalkeeper_passes.csv")),
        PICKFORD_RULE_FILE: pickford_rule(),
        OUTCOMES_FILE: press_outcomes(pd.read_csv(PROCESSED_DIR / "press_beaten_possessions.csv")),
        DEFINITIONS_FILE: pd.DataFrame(DEFINITIONS.items(), columns=["item", "definition"]),
    }
    for path, table in outputs.items():
        table.to_csv(path, index=False)
        print(f"{path.name}: {len(table)} rows")


if __name__ == "__main__":
    main()
