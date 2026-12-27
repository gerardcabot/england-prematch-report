import pandas as pd

from build_up import PROCESSED_DIR
from england_positions import TEAM
from goals import GOALS_FILE, REGULAR_PERIODS, SHOTS_FILE, build_shots
from labels_inputs import NEW_FINDINGS, REPORT_FINDINGS, evidence_for
from lanes_profile import CENTRE, LEFT, RIGHT, SIDES, build_sources
from possession_style_extras import LANE_EDGES_Y
from rivals_common import RIVAL_NAMES, RIVALS
from v3_p06_shots import CENTRAL_ZONE, in_central_zone, summary_row

PREFIX = "v3_p09"
TEAM_METRICS = (
    "rivals_reach_final_third",
    "losses_rival_reaches_final_third",
    "shots_against_after_10_passes",
    "xg_against_open_play",
)
CENTRAL_AGAINST = "shots_against_central_zone"
VS_ENGLAND, OTHER = "vs_england", "other"
ENGLAND_VIEW = {LEFT: RIGHT, CENTRE: CENTRE, RIGHT: LEFT}
DEFINITIONS = {
    "scope": "Euro 2024, normal time (periods 1 and 2).",
    "v3_p09_lanes": (
        "England's seven opponents: completed passes and carries from the middle third (40 <= x < 80) to x >= 80 in the attacking team's view, "
        "by the lane where the entry ends. Restarts taken in the middle third count. Same table as final_third_entries of page 5 (lanes_profile)."
    ),
    "v3_p09_lanes.lane": (
        f"Lane of page 5, edges at y = {LANE_EDGES_Y[0]:.0f} and {LANE_EDGES_Y[-1]:.0f}, named from England's view: "
        "left is the side England defend on their left."
    ),
    "v3_p09_lanes.sample": f"{VS_ENGLAND}: the match against England. {OTHER}: the other matches of the same seven opponents, pooled.",
    "v3_p09_lanes.value": "Entries of the lane divided by all the entries of the sample (n).",
    "v3_p09_lanes_by_opponent": "The same, for each opponent.",
    "v3_p09_shots": "Every shot against England in periods 1 and 2, no penalties. Same rows as goals_shots.csv, in the attacking team's view.",
    "v3_p09_shot_counts": (
        "Shots and goals of v3_p09_shots, in all and by penalty area. all_goals: goals conceded in the tournament, shoot-outs not counted. "
        "penalty_goals and extra_time_goals: goals conceded that are not in v3_p09_shots."
    ),
    "central_zone": f"{CENTRAL_ZONE} Shots and goals of the zone are in v3_p09_shot_counts.",
    "v3_p09_central_zone": (
        "Shots against taken in the central zone, out of all the shots against, for the team that defends. Normal time, no penalties. "
        "median, q1 and q3: the other 23 teams, without the shots England took against them. The gates are the three checks of report_labels.csv."
    ),
    "v3_p09_teams": (
        "One value per team, by the team that defends, from the same rows as report_labels.csv. "
        "The other 23 teams are taken without their match against England. rivals_reach_final_third leaves out rival possessions from corners, "
        "free kicks and StatsBomb play pattern Other (drop balls and penalties)."
    ),
}


def opponent_entries() -> pd.DataFrame:
    entries = build_sources()["final_third_entries"]
    entries = entries[entries["team"].isin(RIVAL_NAMES)]
    faced = entries["match_id"] == entries["team"].map({name: rival.match_id for name, rival in RIVALS.items()})
    return entries.assign(
        sample=faced.map({True: VS_ENGLAND, False: OTHER}),
        lane=entries["side"].map(ENGLAND_VIEW),
    )[["match_id", "team", "sample", "lane"]].rename(columns={"team": "opponent"})


def lane_shares(entries: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    counts = entries.groupby([*keys, "lane"]).size().unstack(fill_value=0)[list(SIDES)]
    table = counts.stack().rename("entries").reset_index()
    table["n"] = table.groupby(keys)["entries"].transform("sum")
    return table.assign(value=table["entries"] / table["n"])


def shots_against() -> pd.DataFrame:
    shots = pd.read_csv(SHOTS_FILE)
    kept = shots[(shots["side"] == "against") & shots["period"].isin(REGULAR_PERIODS)]
    kept = kept.assign(central_zone=in_central_zone(kept))
    return kept[["match_id", "rival", "period", "clock", "player", "x", "y", "xg", "goal", "outside_box", "central_zone", "event_id"]]


def shot_counts(shots: pd.DataFrame) -> pd.DataFrame:
    goals = pd.read_csv(GOALS_FILE)
    conceded = goals[goals["side"] == "against"]
    extra = ~conceded["penalty"] & ~conceded["period"].isin(REGULAR_PERIODS)
    groups = {"all": shots, "in_box": shots[~shots["outside_box"]], "outside_box": shots[shots["outside_box"]],
              "central_zone": shots[shots["central_zone"]]}
    rows = [{"group": name, "shots": len(part), "goals": int(part["goal"].sum())} for name, part in groups.items()]
    left_out = {"all_goals": len(conceded), "penalty_goals": int(conceded["penalty"].sum()), "extra_time_goals": int(extra.sum())}
    if left_out["all_goals"] != rows[0]["goals"] + left_out["penalty_goals"] + left_out["extra_time_goals"]:
        raise ValueError("The goals on the map and the goals left out do not add up")
    return pd.DataFrame(rows + [{"group": name, "goals": value} for name, value in left_out.items()]).astype({"shots": "Int64"})


def central_zone_against() -> pd.DataFrame:
    shots, _, _ = build_shots()
    kept = shots[~shots["penalty"] & shots["period"].isin(REGULAR_PERIODS) & (shots["team"] != TEAM)]
    kept = kept.assign(central_zone=in_central_zone(kept)).drop(columns="team").rename(columns={"opponent": "team"})
    matches = kept.groupby(["team", "match_id"])["central_zone"].agg(total="sum", n="size").astype(float).reset_index()
    teams = matches.groupby("team")[["total", "n"]].sum().reset_index()
    return pd.DataFrame([summary_row(CENTRAL_AGAINST, teams.assign(value=teams["total"] / teams["n"]), matches)])


def team_values() -> pd.DataFrame:
    findings = {finding.metric: finding for finding in (*REPORT_FINDINGS, *NEW_FINDINGS)}
    frames = []
    for metric in TEAM_METRICS:
        evidence = evidence_for(findings[metric])
        rows = pd.concat([evidence.matches.assign(unit=TEAM), evidence.others])
        sums = rows.groupby("unit")[["total", "n"]].sum().rename_axis("team").reset_index()
        frames.append(sums.assign(metric=metric, value=sums["total"] / sums["n"]))
    return pd.concat(frames, ignore_index=True)[["metric", "team", "total", "n", "value"]]


def main() -> None:
    entries, shots = opponent_entries(), shots_against()
    tables = {
        "lanes": lane_shares(entries, ["sample"]),
        "lanes_by_opponent": lane_shares(entries, ["opponent", "sample"]),
        "shots": shots,
        "shot_counts": shot_counts(shots),
        "central_zone": central_zone_against(),
        "teams": team_values(),
        "definitions": pd.DataFrame(DEFINITIONS.items(), columns=["item", "definition"]),
    }
    for name, table in tables.items():
        table.to_csv(PROCESSED_DIR / f"{PREFIX}_{name}.csv", index=False)
        print(f"{PREFIX}_{name}.csv: {len(table)} rows")


if __name__ == "__main__":
    main()
