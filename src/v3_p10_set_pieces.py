import pandas as pd

from build_up import PROCESSED_DIR, load_match
from england_positions import TEAM
from possession_style import REGULAR_PERIODS
from set_piece_common import delivery_position
from set_piece_free_kicks import build_tables

PATHS_FILE = PROCESSED_DIR / "v3_p10_corner_paths.csv"
COUNTS_FILE = PROCESSED_DIR / "v3_p10_corner_counts.csv"
CORNER_PLAYERS_FILE = PROCESSED_DIR / "v3_p10_corner_players.csv"
TEAMS_FILE = PROCESSED_DIR / "v3_p10_free_kick_teams.csv"
SUMMARY_FILE = PROCESSED_DIR / "v3_p10_free_kick_summary.csv"
MAP_FILE = PROCESSED_DIR / "v3_p10_free_kick_map.csv"
PLAYERS_FILE = PROCESSED_DIR / "v3_p10_free_kick_players.csv"
DEFINITIONS_FILE = PROCESSED_DIR / "v3_p10_definitions.csv"

ENGLAND_FIRST, RIVAL_FIRST, NOBODY, SHORT = "england", "rival", "nobody", "short_no_cross"
SHORT_ZONE = "short, no cross"
TAKER, FIRST_TOUCH = "taker", "first_touch"
BOTH_SIDES = "both"
TOUCH_ORDER = (ENGLAND_FIRST, RIVAL_FIRST, NOBODY, SHORT)
ZONES = {"all": ("middle", "final"), "middle_third": ("middle",), "final_third": ("final",)}

DEFINITIONS = {
    "corner scope": "Every corner in England's 7 matches, extra time included. Copied from corner_cases_england.csv.",
    "corner paths": "Straight lines in StatsBomb coordinates, attacking team towards x = 120, from the start to the end of the pass. "
    "A short corner followed by a cross within 8 s has two lines: the short pass and the cross. The real flight of the ball is curved.",
    "first touch": "england, rival: who touches the ball first after the delivery. nobody: play stops before a touch. "
    "short_no_cross: short corner without a cross within 8 s, so there is no delivery to contest.",
    "corner players": "England players only, extra time included. role taker: who takes England's corners, by corner_side and foot. "
    "role first_touch: who touches first in the corners where England touch first (corner_side both), in England's corners (side for) and corners against (side against). "
    "n: corners taken by England, or corners where England touch first.",
    "with_shot": "Non-penalty shot by the attacking team within 14 s of the corner, before the phase ends (corner_cases_definitions.csv).",
    "attacking free kick": "Free kick taken outside the own third, not quick, with the ball in the opponent half within 5 s "
    "(is_attacking_free_kick in set_piece_starts.csv). A Pressure event does not count as the ball: it gives the place of the player who presses.",
    "free kick scope": "Periods 1 and 2 (normal time). The other 23 teams without their match against England.",
    "per_100": "Attacking free kicks divided by the team's own possessions, times 100. A possession with only administrative events, such as Starting XI and Half Start, is not counted. "
    "Same rule as the label attacking_free_kicks_per_100. "
    "By third: same divisor, only the free kicks taken in that third.",
    "median, q1, q3": "Quartiles of the values of the other 23 teams.",
    "rank": "1 is the highest value of the 24 teams.",
    "free kick map": "Place where the free kick is taken (x, y), England towards x = 120. fouled: England player who was fouled.",
}


def corner_touch(case: pd.Series) -> str:
    if case["zone_depth"] == SHORT_ZONE:
        return SHORT
    if pd.isna(case["first_contact_team"]):
        return NOBODY
    return ENGLAND_FIRST if case["first_contact_team"] == TEAM else RIVAL_FIRST


def corner_paths(cases: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, case in cases.iterrows():
        shared = {
            "side": case["side"], "case_number": case["case_number"], "opponent": case["opponent"],
            "first_touch": corner_touch(case), "with_shot": case["with_shot"],
        }
        lines = [(case["corner_x"], case["corner_y"], case["corner_end_x"], case["corner_end_y"])]
        if case["crossed_after_short"]:
            events = load_match(case["match_id"])
            position = next(i for i, event in enumerate(events) if event["id"] == case["event_id"])
            cross = events[delivery_position(events, position)]
            lines.append((*cross["location"][:2], *cross["pass"]["end_location"][:2]))
        for number, (x, y, end_x, end_y) in enumerate(lines, start=1):
            rows.append({**shared, "line": number, "last": number == len(lines), "x": x, "y": y, "end_x": end_x, "end_y": end_y})
    return pd.DataFrame(rows)


def corner_counts(paths: pd.DataFrame, cases: pd.DataFrame) -> pd.DataFrame:
    corners = paths[paths["last"]]
    rows = []
    for side, part in corners.groupby("side"):
        counts = {touch: int((part["first_touch"] == touch).sum()) for touch in TOUCH_ORDER}
        goals = int(cases.loc[cases["side"] == side, "goals"].sum())
        largest = part["opponent"].value_counts()
        rows.append(
            {
                "side": side, "corners": len(part), **counts, "with_shot": int(part["with_shot"].sum()), "goals": goals,
                "most_opponent": largest.index[0], "most_opponent_corners": int(largest.iloc[0]),
            }
        )
    return pd.DataFrame(rows)


def corner_players(cases: pd.DataFrame) -> pd.DataFrame:
    own = cases[cases["side"] == "for"]
    first = cases[cases.apply(corner_touch, axis=1) == ENGLAND_FIRST]
    takers = own.groupby(["side", "corner_side", "taker", "foot"]).size().rename("corners").reset_index()
    touches = first.groupby(["side", "first_contact_player"]).size().rename("corners").reset_index()
    table = pd.concat(
        [
            takers.rename(columns={"taker": "player"}).assign(role=TAKER, n=len(own)),
            touches.rename(columns={"first_contact_player": "player"}).assign(
                role=FIRST_TOUCH, corner_side=BOTH_SIDES, n=touches["side"].map(first["side"].value_counts())
            ),
        ]
    )
    order = ["side", "role", "corner_side", "corners", "player"]
    table = table.sort_values(order, ascending=[True, True, True, False, True])
    return table[["side", "role", "corner_side", "player", "foot", "corners", "n"]]


def free_kick_teams(kicks: pd.DataFrame, possessions: pd.DataFrame) -> pd.DataFrame:
    counts = kicks[kicks["opponent"] != TEAM].groupby(["team", "third"]).size().unstack(fill_value=0)
    owned = possessions[possessions["opponent"] != TEAM].groupby("team").size()
    rows = [
        {"zone": zone, "team": team, "free_kicks": int(counts.loc[team, list(thirds)].sum()), "possessions": int(owned[team])}
        for zone, thirds in ZONES.items()
        for team in owned.index
    ]
    table = pd.DataFrame(rows)
    return table.assign(per_100=table["free_kicks"] / table["possessions"] * 100)


def free_kick_summary(teams: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for zone, part in teams.groupby("zone", sort=False):
        own, others = part[part["team"] == TEAM].iloc[0], part.loc[part["team"] != TEAM, "per_100"]
        rows.append(
            {
                "zone": zone, "free_kicks": own["free_kicks"], "possessions": own["possessions"], "per_100": own["per_100"],
                "q1": others.quantile(0.25), "median": others.median(), "q3": others.quantile(0.75),
                "rank": int((others > own["per_100"]).sum()) + 1, "teams": len(part),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    cases = pd.read_csv(PROCESSED_DIR / "corner_cases_england.csv")
    paths = corner_paths(cases)
    paths.to_csv(PATHS_FILE, index=False)
    corner_counts(paths, cases).to_csv(COUNTS_FILE, index=False)
    corner_players(cases).to_csv(CORNER_PLAYERS_FILE, index=False)

    every_kick, possessions, _, _ = build_tables()
    regular = every_kick["period"].isin(REGULAR_PERIODS) & (every_kick["side"] == "for")
    kicks = every_kick[regular & every_kick["is_attacking_free_kick"]]
    owned = possessions[possessions["period"].isin(REGULAR_PERIODS) & (possessions["side"] == "for")]
    teams = free_kick_teams(kicks, owned)
    teams.to_csv(TEAMS_FILE, index=False)
    free_kick_summary(teams).to_csv(SUMMARY_FILE, index=False)
    own = kicks[kicks["team"] == TEAM]
    own[["match_id", "opponent", "clock", "x", "y", "third", "lane", "fk_type", "award", "fouled", "shots"]].to_csv(MAP_FILE, index=False)
    own["fouled"].value_counts().rename_axis("player").rename("free_kicks").reset_index().assign(n=len(own)).to_csv(PLAYERS_FILE, index=False)
    pd.DataFrame(DEFINITIONS.items(), columns=["item", "definition"]).to_csv(DEFINITIONS_FILE, index=False)
    print(f"Wrote eight v3_p10 files to {PROCESSED_DIR.name}")


if __name__ == "__main__":
    main()
