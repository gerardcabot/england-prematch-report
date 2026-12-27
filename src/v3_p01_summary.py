import pandas as pd

from build_up import PROCESSED_DIR
from england_positions import TEAM
from goals import build_shots
from set_piece_penalties import SHOOTOUT_PERIOD

MATCHES_FILE = PROCESSED_DIR / "v3_p01_matches.csv"
DEFINITIONS_FILE = PROCESSED_DIR / "v3_p01_definitions.csv"
EXTRA_TIME_PERIOD = 3
DEFINITIONS = {
    "scope": "England's 7 matches at Euro 2024. Goals include extra time and leave out shoot-out kicks.",
    "goals_for, goals_against": "Rows of goals_list.csv for each match and side.",
    "extra_time": "The match has a period 3 in timeline_periods.csv.",
    "shootout_for, shootout_against": "Shoot-out kicks scored, from goalkeeper_penalties.csv. Empty without a shoot-out.",
    "xg_for, xg_against": "Sum of StatsBomb xG of every shot by England and by the rival, periods 1 to 4: extra time and penalties in play included, shoot-out kicks left out.",
    "stage, formation": "From lineup_starting_xi.csv. Formation: the one England start with, as coded by StatsBomb.",
}


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / f"{name}.csv")


def shootout_goals(kicks: pd.DataFrame, match_id: int, own: bool) -> int | None:
    match_kicks = kicks[(kicks["match_id"] == match_id) & (kicks["context"] == "shootout")]
    if match_kicks.empty:
        return None
    side = match_kicks[(match_kicks["team"] == TEAM) == own]
    return int((side["outcome"] == "Goal").sum())


def match_xg() -> pd.DataFrame:
    shots, _, _ = build_shots()
    england = shots[(shots["period"] < SHOOTOUT_PERIOD) & ((shots["team"] == TEAM) | (shots["opponent"] == TEAM))]
    side = (england["team"] == TEAM).map({True: "for", False: "against"})
    return england.groupby(["match_id", side])["xg"].sum().unstack()


def build_matches() -> pd.DataFrame:
    line_ups = read("lineup_starting_xi")[["match_id", "match_date", "opponent", "stage", "formation"]].drop_duplicates()
    goals, periods, kicks = read("goals_list"), read("timeline_periods"), read("goalkeeper_penalties")
    scored = goals.groupby(["match_id", "side"]).size().unstack(fill_value=0)
    with_extra_time = set(periods.loc[periods["period"] == EXTRA_TIME_PERIOD, "match_id"])
    xg = match_xg()
    matches = line_ups.sort_values("match_date").reset_index(drop=True)
    return matches.assign(
        goals_for=matches["match_id"].map(scored["for"]).fillna(0).astype(int),
        goals_against=matches["match_id"].map(scored["against"]).fillna(0).astype(int),
        xg_for=matches["match_id"].map(xg["for"]),
        xg_against=matches["match_id"].map(xg["against"]),
        extra_time=matches["match_id"].isin(with_extra_time),
        shootout_for=pd.array([shootout_goals(kicks, match_id, True) for match_id in matches["match_id"]], dtype="Int64"),
        shootout_against=pd.array([shootout_goals(kicks, match_id, False) for match_id in matches["match_id"]], dtype="Int64"),
    )


def main() -> None:
    build_matches().to_csv(MATCHES_FILE, index=False)
    pd.DataFrame(DEFINITIONS.items(), columns=["item", "definition"]).to_csv(DEFINITIONS_FILE, index=False)
    print(f"Wrote two v3_p01 files to {PROCESSED_DIR.name}")


if __name__ == "__main__":
    main()
