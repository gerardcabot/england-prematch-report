import pandas as pd

from build_up import PROCESSED_DIR
from england_positions import TEAM
from final_third_attack import BOX_X, SIX_YARD_Y
from goals import GOALS_FILE, REGULAR_PERIODS, build_shots
from labels import label_metric
from possession_style_extras import LONG_POSSESSION_PASSES
from report_data import LABELS_FILE, label_row
from set_piece_common import REACH_THIRD_SECONDS, SET_PIECE_CAP

SHOTS_FILE = PROCESSED_DIR / "v3_p06_shots.csv"
TEAMS_FILE = PROCESSED_DIR / "v3_p06_teams.csv"
MATCHES_FILE = PROCESSED_DIR / "v3_p06_matches.csv"
SUMMARY_FILE = PROCESSED_DIR / "v3_p06_summary.csv"
PLAYERS_FILE = PROCESSED_DIR / "v3_p06_players.csv"
COUNTS_FILE = PROCESSED_DIR / "v3_p06_counts.csv"
DEFINITIONS_FILE = PROCESSED_DIR / "v3_p06_definitions.csv"

TEAMS = 24
TOLERANCE = 1e-9
SOLID = "SOLID"
LONG, SET_PIECE, QUICK, OTHER = "shots_after_10_passes", "shots_after_set_piece", "shots_quick_attack", "shots_other_moves"
SOURCES = (LONG, SET_PIECE, QUICK, OTHER)
OUTSIDE, CHANCE, VOLUME, TOP_SHOOTER = "shots_outside_box", "xg_per_shot", "shots_per_match", "top_shooter_share"
CENTRAL = "shots_central_zone"
CENTRAL_ZONE = (
    f"The width of the six-yard box (y from {SIX_YARD_Y[0]:.0f} to {SIX_YARD_Y[1]:.0f}), from the goal line to the edge of the penalty area "
    f"(x >= {BOX_X:.0f}), in the view of the team that shoots. Edges included. Fixed before counting; same zone on pages 6 and 9."
)
DEFINITIONS = {
    "scope": (
        "Euro 2024, periods 1 and 2 (normal time, stoppage time included), no penalties. "
        "The other 23 teams are counted without their matches against England."
    ),
    "source": "Every shot has one source: the first of the four rules below that applies, in this order. The four counts add up to all the shots.",
    LONG: f"1. The shooting team attempted {LONG_POSSESSION_PASSES} or more passes in the possession before the shot. Same count as in report_labels.csv.",
    SET_PIECE: f"2. Shot in the phase of a corner, free kick or throw-in, at most {SET_PIECE_CAP:.0f} s after it. Direct free kicks included.",
    QUICK: f"3. Shot at most {REACH_THIRD_SECONDS:.0f} s after the start of the possession, wherever it starts.",
    OTHER: f"4. The rest: fewer than {LONG_POSSESSION_PASSES} passes and more than {REACH_THIRD_SECONDS:.0f} s of possession.",
    OUTSIDE: "Shots taken outside the penalty area, out of all shots.",
    CENTRAL: f"Shots taken in the central zone, out of all shots. {CENTRAL_ZONE}",
    "players.shots": "Shots of the player, same shots as the map.",
    "players.created": (
        "Key passes: the last pass before a shot of a teammate, linked by StatsBomb with shot.key_pass_id. Same shots as the map. "
        "Corners and free kicks included. Shots without a key pass have no creator."
    ),
    "players.total": "shots + created: the order of the list.",
    CHANCE: "Sum of StatsBomb xG divided by shots: the average chance of scoring of one shot.",
    VOLUME: "Shots divided by matches played.",
    TOP_SHOOTER: "Shots of the player with most shots in the team, out of all the shots of the team.",
    "value": "Total divided by n, over all the matches of the team.",
    "median": "Median of the other 23 teams, printed as median on the page.",
    "rank": "1 is the highest value of the 24 teams. Highest does not mean best.",
    "matches_same_side": "England matches whose own value falls on the same side of the median as the value of the 7 matches together.",
    "gates": (
        "Same three checks as report_labels.csv: outside the middle half of the other teams; still outside after removing any one match; "
        "enough cases for the spread between teams."
    ),
    "less_certain": "True unless the measure has the label SOLID in report_labels.csv. Measures that are not in that catalogue are always True.",
}


def in_central_zone(shots: pd.DataFrame) -> pd.Series:
    return (shots["x"] >= BOX_X) & shots["y"].between(*SIX_YARD_Y)


def source_of(shot: pd.Series) -> str:
    if shot["long_possession"]:
        return LONG
    if shot["set_piece_14s"]:
        return SET_PIECE
    return QUICK if shot["seconds_in_possession"] <= REACH_THIRD_SECONDS else OTHER


def page_shots() -> pd.DataFrame:
    shots, _, _ = build_shots()
    kept = shots[~shots["penalty"] & shots["period"].isin(REGULAR_PERIODS) & (shots["opponent"] != TEAM)].copy()
    kept["source"] = kept.apply(source_of, axis=1)
    kept["central_zone"] = in_central_zone(kept)
    return kept


def match_rows(shots: pd.DataFrame) -> pd.DataFrame:
    values = {source: shots["source"] == source for source in SOURCES} | {
        OUTSIDE: shots["outside_box"], CENTRAL: shots["central_zone"], CHANCE: shots["xg"],
    }
    keys = ["team", "opponent", "match_id"]
    tables = [
        shots[keys].assign(total=value.astype(float)).groupby(keys)["total"].agg(total="sum", n="size").reset_index().assign(metric=metric)
        for metric, value in values.items()
    ]
    volume = shots.groupby(keys).size().rename("total").reset_index().assign(n=1, metric=VOLUME)
    return pd.concat([*tables, volume], ignore_index=True)[["metric", *keys, "total", "n"]]


def top_shooters(shots: pd.DataFrame) -> pd.DataFrame:
    by_player = shots.groupby(["team", "player"]).size().groupby("team")
    return pd.DataFrame({"total": by_player.max(), "n": by_player.sum()}).reset_index().assign(metric=TOP_SHOOTER)


def team_values(matches: pd.DataFrame, shots: pd.DataFrame) -> pd.DataFrame:
    sums = matches.groupby(["metric", "team"], sort=False)[["total", "n"]].sum().reset_index()
    teams = pd.concat([sums, top_shooters(shots)], ignore_index=True)
    if not (teams.groupby("metric")["team"].nunique() == TEAMS).all():
        raise ValueError(f"A measure does not have a value for the {TEAMS} teams")
    return teams.assign(value=teams["total"] / teams["n"])[["metric", "team", "total", "n", "value"]]


def catalogue_label(metric: str) -> str | None:
    return str(label_row(metric)["label"]) if metric in set(pd.read_csv(LABELS_FILE)["metric"]) else None


def summary_row(metric: str, teams: pd.DataFrame, matches: pd.DataFrame) -> dict:
    own, others = teams[teams["team"] == TEAM].iloc[0], teams[teams["team"] != TEAM]
    label = catalogue_label(metric)
    row = {
        "metric": metric,
        "total": own["total"],
        "n": own["n"],
        "value": own["value"],
        "median": others["value"].median(),
        "lowest": others["value"].min(),
        "highest": others["value"].max(),
        "rank": int((teams["value"] > own["value"]).sum()) + 1,
        "teams": len(teams),
        "catalogue_label": label,
        "less_certain": label != SOLID,
    }
    if matches.empty:
        return row
    rows = matches.rename(columns={"team": "unit"})
    checks = label_metric(rows[rows["unit"] == TEAM], rows[rows["unit"] != TEAM])
    names = ("q1", "q3", "matches_same_side", "matches_with_cases", "leave_one_out_low", "leave_one_out_high",
             "gate_1_different", "gate_2_any_match_removed", "gate_3_enough_cases")
    return row | {name: getattr(checks, name) for name in names}


def count_rows(shots: pd.DataFrame) -> pd.DataFrame:
    goals = pd.read_csv(GOALS_FILE)
    scored = goals[goals["side"] == "for"]
    extra = ~scored["penalty"] & ~scored["period"].isin(REGULAR_PERIODS)
    groups = {"all": shots, "in_box": shots[~shots["outside_box"]], "outside_box": shots[shots["outside_box"]],
              "central_zone": shots[shots["central_zone"]]}
    rows = [{"group": name, "shots": len(part), "goals": int(part["goal"].sum())} for name, part in groups.items()]
    left_out = {"all_goals": len(scored), "penalty_goals": int(scored["penalty"].sum()), "extra_time_goals": int(extra.sum())}
    if left_out["all_goals"] != rows[0]["goals"] + left_out["penalty_goals"] + left_out["extra_time_goals"]:
        raise ValueError("The goals on the map and the goals left out do not add up")
    return pd.DataFrame(rows + [{"group": name, "goals": value} for name, value in left_out.items()]).astype({"shots": "Int64"})


def player_rows(shots: pd.DataFrame) -> pd.DataFrame:
    own = shots.groupby("player").agg(shots=("xg", "size"), xg=("xg", "sum"), goals=("goal", "sum"))
    created = shots.groupby("assister").size().rename("created")
    players = own.join(created, how="outer").fillna(0).rename_axis("player").reset_index()
    players = players.astype({"shots": int, "goals": int, "created": int})
    players["total"] = players["shots"] + players["created"]
    return players.sort_values(["total", "shots", "xg"], ascending=False)[["player", "shots", "created", "total", "xg", "goals"]]


def export() -> pd.DataFrame:
    shots = page_shots()
    england = shots[shots["team"] == TEAM]
    matches = match_rows(shots)
    teams = team_values(matches, shots)
    summary = pd.DataFrame(
        [summary_row(metric, rows, matches[matches["metric"] == metric]) for metric, rows in teams.groupby("metric", sort=False)]
    )
    catalogue, long_row = label_row(LONG), summary.set_index("metric").loc[LONG]
    if any(abs(long_row[name] - catalogue[name]) > TOLERANCE for name in ("value", "median", "n")):
        raise ValueError(f"{LONG}: the new count and the label catalogue disagree")
    if summary.set_index("metric").loc[list(SOURCES), "total"].sum() != len(england):
        raise ValueError("The four sources do not add up to all the shots")
    columns = ["match_id", "opponent", "period", "minute_label", "player", "assister", "x", "y", "xg", "goal", "outside_box", "central_zone", "source",
               "passes_attempted", "seconds_in_possession", "origin", "event_id"]
    england[columns].to_csv(SHOTS_FILE, index=False)
    teams.to_csv(TEAMS_FILE, index=False)
    matches[matches["team"] == TEAM].assign(value=lambda rows: rows["total"] / rows["n"]).to_csv(MATCHES_FILE, index=False)
    summary.to_csv(SUMMARY_FILE, index=False)
    player_rows(england).to_csv(PLAYERS_FILE, index=False)
    count_rows(england).to_csv(COUNTS_FILE, index=False)
    pd.DataFrame(DEFINITIONS.items(), columns=["name", "definition"]).to_csv(DEFINITIONS_FILE, index=False)
    return summary


if __name__ == "__main__":
    print(export().to_string(index=False))
