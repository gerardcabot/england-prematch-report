import pandas as pd

from build_up import PROCESSED_DIR
from england_positions import TEAM
from labels_inputs import NEW_FINDINGS, REPORT_FINDINGS, Finding, evidence_for
from report_data import label_row

TEAMS_FILE = PROCESSED_DIR / "v3_p03_teams.csv"
SUMMARY_FILE = PROCESSED_DIR / "v3_p03_summary.csv"
SELECTION_FILE = PROCESSED_DIR / "v3_p03_selection.csv"
DEFINITIONS_FILE = PROCESSED_DIR / "v3_p03_definitions.csv"
TEAMS = 24
TOLERANCE = 1e-9
WITH_BALL, WITHOUT_BALL = "with_ball", "without_ball"

CHOSEN = {
    "forward_passes": (WITH_BALL, "Do they play forward?"),
    "possessions_10_plus_passes": (WITH_BALL, "How long do they keep the ball?"),
    "ball_wins_reach_final_third": (WITH_BALL, "Do they attack fast after winning it?"),
    "entries_end_wide_right": (WITH_BALL, "Which side do they arrive on?"),
    "crosses_share": (WITH_BALL, "Do they cross?"),
    "xg_for_open_play": (WITH_BALL, "How much do they create in open play?"),
    "short_build_ups_challenged": (WITHOUT_BALL, "Do they contest the rival build-up?"),
    "tackles_v_dribbled_past": (WITHOUT_BALL, "Can rivals dribble past them?"),
    "rivals_reach_final_third": (WITHOUT_BALL, "Do rivals arrive near their goal?"),
    "losses_rival_reaches_final_third": (WITHOUT_BALL, "Do rivals attack fast after winning it?"),
    "shots_against_clear": (WITHOUT_BALL, "Do rivals shoot with a clear sight of goal?"),
    "xg_against_open_play": (WITHOUT_BALL, "How much do rivals create in open play?"),
}

DEAD_BALL = "Dead ball or restart: page 10, not open-play style"
SAME_SIDE = "Same question as entries_end_wide_right, which has more cases"
FEW_COUNTERS = "Counter-attack shots are too few per team; speed is already covered"
LEFT_OUT = {
    "changes_before_half_time": "Substitutions, not style",
    "goal_kicks_long": "Goalkeeper distribution: page 4",
    "long_first_passes_right": "Goalkeeper and first pass detail: page 4",
    "box_entries_wide_left": SAME_SIDE,
    "box_entries_inside_left": SAME_SIDE,
    "box_entries_wide_right": SAME_SIDE,
    "fast_attacks_right": SAME_SIDE,
    "shots_box_ball_wide_right": SAME_SIDE,
    "shots_last_wide_right": SAME_SIDE,
    "np_xg_per_box_possession": "Same question as xg_for_open_play",
    "build_ups_challenged": "Same question as short_build_ups_challenged, which leaves out build-ups that go long",
    "short_build_ups_reach_final_third": "Same question as rivals_reach_final_third, which has more cases",
    "reach_final_third_pressed": "Depends on the rival's press: page 4",
    "reach_final_third_not_pressed": "Depends on the rival's press: page 4",
    "middle_losses_with_rival_shot": "Same question as losses_rival_reaches_final_third, which has more cases",
    "shots_after_loose_ball": "How shots start: page 6",
    "shots_after_10_passes": "Same question as possessions_10_plus_passes, which has more cases; shown on page 6",
    "shots_assisted_by_cross": "Same question as crosses_share, which has more cases",
    "shots_against_after_10_passes": "How shots against start: page 9",
    "xg_for_counter": FEW_COUNTERS,
    "xg_against_counter": FEW_COUNTERS,
    "attacking_free_kicks_per_100": DEAD_BALL,
    "attacking_free_kicks_with_shot": DEAD_BALL,
    "corners_against_with_shot": DEAD_BALL,
    "xg_for_corner": DEAD_BALL,
    "xg_for_free_kick": DEAD_BALL,
    "xg_against_corner": DEAD_BALL,
    "xg_against_free_kick": DEAD_BALL,
    "throw_ins_kept": DEAD_BALL,
    "throw_ins_final_third_kept": DEAD_BALL,
    "kick_offs_second_pass_long": DEAD_BALL,
}

DEFINITIONS = {
    "scope": "Euro 2024, 51 matches, periods 1 and 2 (normal time). The other 23 teams are counted without their matches against England.",
    "selection": "Start from the team measures in report_labels.csv. Keep one measure per open-play style question. When two measures "
    "answer the same question, normally keep the one with more cases; the reason for each measure left out is in v3_p03_selection.csv. "
    "The questions were written knowing the labels, so this is a readable summary, not a blind sample.",
    "value": "Sum of cases that meet the condition divided by all cases, over all the matches of the team. xG rows are per 90 minutes.",
    "median": "Median of the other 23 teams, printed as median on the page.",
    "rank": "1 is the highest value of the 24 teams. Highest does not mean best.",
    "forward_passes": "Passes whose angle is within 45 degrees of straight ahead, out of all passes.",
    "possessions_10_plus_passes": "Possessions with 10 or more passes, completed or not, out of all possessions.",
    "ball_wins_reach_final_third": "Ball wins in play, starting before the final third, after which a completed pass or a carry that starts within 15 seconds of live play "
    "ends in the final third (the ball can arrive after the 15 seconds), or a receipt, a shot or a completed dribble happens there within that time.",
    "entries_end_wide_right": "Completed passes and carries from the middle third to the final third that end in the right wing lane (18 yards wide), out of all.",
    "crosses_share": "Crosses out of all open-play passes that start in the final third.",
    "xg_for_open_play": "Expected goals per 90 minutes from open play. Left out: penalties, shots in counter-attacks (StatsBomb play pattern From Counter) and shots in a "
    "set-piece phase. A set-piece phase starts with a corner, a free kick or a throw-in of the same team and lasts at most 14 seconds; it ends earlier at the next restart "
    "or stoppage, when the opponent controls the ball, or when the team plays the ball in its own half after crossing the halfway line.",
    "short_build_ups_challenged": "Rival possessions that start in the rival's own third with a short first pass (Wyscout length rule) and in which the "
    "team makes a pressure, tackle, interception or foul anywhere on the pitch and at any point of the possession (or wins the ball from it with a tackle or an interception). "
    "Possessions from corners, free kicks and StatsBomb play pattern Other (drop balls and penalties) are left out.",
    "tackles_v_dribbled_past": "Tackles attempted divided by tackles attempted plus times dribbled past. Tackles won and lost both count. "
    "Left out: those in rival possessions from corners, free kicks and StatsBomb play pattern Other (drop balls and penalties). Throw-ins stay.",
    "rivals_reach_final_third": "Rival possessions in which the rival controls the ball in the final third. Possessions from corners, free kicks and "
    "StatsBomb play pattern Other (drop balls and penalties) are left out.",
    "losses_rival_reaches_final_third": "Balls lost in play after which the rival controls the ball in the final third within 15 seconds. "
    "Rival wins already in that third are left out.",
    "shots_against_clear": "Non-penalty shots faced with no outfield defender inside the triangle between the ball and the posts.",
    "xg_against_open_play": "The same count as xg_for_open_play, for the shots faced.",
}


def team_findings() -> dict[str, Finding]:
    return {finding.metric: finding for finding in (*REPORT_FINDINGS, *NEW_FINDINGS) if finding.kind == "team"}


def team_values(finding: Finding) -> pd.DataFrame:
    evidence = evidence_for(finding)
    if evidence is None:
        raise ValueError(f"No team values for {finding.metric}")
    rows = pd.concat([evidence.matches, evidence.others]).rename(columns={"unit": "team"})
    sums = rows.groupby("team", as_index=False)[["total", "n"]].sum()
    if len(sums) != TEAMS or not (sums["n"] > 0).all():
        raise ValueError(f"{finding.metric} does not have a value for the {TEAMS} teams")
    return sums.assign(metric=finding.metric, value=sums["total"] / sums["n"])[["metric", "team", "total", "n", "value"]]


def summary_row(metric: str, teams: pd.DataFrame) -> dict:
    own, others = teams[teams["team"] == TEAM].iloc[0], teams.loc[teams["team"] != TEAM, "value"]
    catalogue = label_row(metric)
    for name, value in (("value", own["value"]), ("n", own["n"]), ("median", others.median())):
        if abs(value - catalogue[name]) > TOLERANCE:
            raise ValueError(f"{metric}: {name} is {value}, the label catalogue has {catalogue[name]}")
    side, question = CHOSEN[metric]
    return {
        "metric": metric,
        "side": side,
        "question": question,
        "label": catalogue["label"],
        "total": own["total"],
        "n": own["n"],
        "value": own["value"],
        "median": others.median(),
        "rank": int((teams["value"] > own["value"]).sum()) + 1,
        "teams": len(teams),
    }


def selection_table(findings: dict[str, Finding]) -> pd.DataFrame:
    if set(findings) != set(CHOSEN) | set(LEFT_OUT) or set(CHOSEN) & set(LEFT_OUT):
        raise ValueError("Every team measure of the catalogue needs one decision")
    return pd.DataFrame(
        [
            {
                "metric": metric,
                "finding": finding.name,
                "label": label_row(metric)["label"],
                "n": label_row(metric)["n"],
                "chosen": metric in CHOSEN,
                "reason": CHOSEN[metric][1] if metric in CHOSEN else LEFT_OUT[metric],
            }
            for metric, finding in findings.items()
        ]
    )


def export() -> pd.DataFrame:
    findings = team_findings()
    selection_table(findings).to_csv(SELECTION_FILE, index=False)
    teams = {metric: team_values(findings[metric]) for metric in CHOSEN}
    pd.concat(teams.values()).to_csv(TEAMS_FILE, index=False)
    summary = pd.DataFrame([summary_row(metric, rows) for metric, rows in teams.items()])
    summary.to_csv(SUMMARY_FILE, index=False)
    pd.DataFrame(DEFINITIONS.items(), columns=["item", "definition"]).to_csv(DEFINITIONS_FILE, index=False)
    return summary


if __name__ == "__main__":
    print(export().drop(columns="question").to_string(index=False))
