import pandas as pd

import central_circulation
import final_third_attack
from build_up import PROCESSED_DIR
from england_positions import TEAM
from players_common import load_matches
from players_threat import Lookups, is_kind, is_penalty_shot, is_restart_pass
from possession_style import REGULAR_PERIODS
from possession_style_extras import LANE_EDGES_Y, LANES, lane_name

LEFT, CENTRE, RIGHT = "left", "centre", "right"
SIDES = (LEFT, CENTRE, RIGHT)
SIDE_OF_LANE = {lane: LEFT if lane == LANES[0] else RIGHT if lane == LANES[-1] else CENTRE for lane in LANES}
NO_ENTRY = "no_entry"
SHARE_METRICS = ("touches", "final_third_entries", "box_entries", "shots_after_entry", "xt_added")
RATE_METRIC = "entries_ending_in_shot"
MATCH_METRICS = ("final_third_entries", "box_entries")
POSSESSION_KEY = ["match_id", "team", "period", "possession"]
CELL_KEY = ["match_id", "team", "opponent", "side"]
QUARTILES = {"q1": 0.25, "median": 0.5, "q3": 0.75}
SUMMARY_FILE = PROCESSED_DIR / "lanes_profile_summary.csv"
TEAMS_FILE = PROCESSED_DIR / "lanes_profile_teams.csv"
MATCHES_FILE = PROCESSED_DIR / "lanes_profile_matches.csv"
PLAYERS_FILE = PROCESSED_DIR / "lanes_profile_players.csv"
RECONCILIATION_FILE = PROCESSED_DIR / "lanes_profile_entry_counts.csv"
DEFINITIONS_FILE = PROCESSED_DIR / "lanes_profile_definitions.csv"

DEFINITIONS = {
    "scope": "Euro 2024, 51 matches, periods 1 and 2 (normal time). Reference: the other 23 teams, without their matches against England.",
    "side": f"Lanes of the labelled metrics. left: y < {LANE_EDGES_Y[0]:.0f}; right: y >= {LANE_EDGES_Y[-1]:.0f}; centre: the three inside lanes together, "
    "between the box lines. The centre is 44 yards wide and each wing 18, so a lane is compared with the same lane of other teams.",
    "touches": "Start lane of each touch: completed pass, clean receipt, completed dribble, won tackle, interception, clearance, block, "
    "goalkeeper action or non-penalty shot. Restart passes and their receipts are left out.",
    "final_third_entries": "End lane of each completed pass or carry from the middle third (40 <= x < 80) to x >= 80. Restarts taken in the middle "
    "third count. Same cases as the label entries_end_wide_right.",
    "box_entries": "Start lane of each completed pass, carry or dribble from outside to inside the box, in own possession, without restarts. "
    "Same cases as the label box_entries_wide_right.",
    "shots_after_entry": "Non-penalty shots, each given to the lane of the last final-third entry before it in the same possession. "
    "Shots without such an entry are left out of the shares.",
    "entries_ending_in_shot": "shots_after_entry divided by final_third_entries of the same lane.",
    "xt_added": "Start lane of each completed pass or carry, without restarts. Sum of xT at the end minus xT at the start "
    "(open_xt_12x8_v1 grid).",
    "players": "England, right lane only. made: who passes, carries or dribbles, out of all entries. received: who gets the pass, out of the entries by pass.",
    "median, q1, q3": "Quartiles of the team values of the other 23 teams.",
    "rank": "1 is the highest value of the 24 teams.",
}


def regular(table: pd.DataFrame) -> pd.DataFrame:
    return table[table["period"].isin(REGULAR_PERIODS)]


def with_side(table: pd.DataFrame, lane_column: str) -> pd.DataFrame:
    return table.assign(side=table[lane_column].map(SIDE_OF_LANE))


def touch_table() -> pd.DataFrame:
    matches = load_matches()
    lookups = Lookups(matches)
    rows = []
    for match in matches:
        teams = sorted({team for team, _ in match.starters})
        opponents = dict(zip(teams, reversed(teams)))
        for event in match.events:
            restart_receipt = is_kind(event, "Ball Receipt*") and event["id"] in lookups.delivery_receipts
            if "location" not in event or is_restart_pass(event) or restart_receipt:
                continue
            touch = not is_penalty_shot(event) if is_kind(event, "Shot") else lookups.is_touch(event)
            if touch:
                team = event["team"]["name"]
                rows.append((match.match_id, team, opponents[team], event["period"], lane_name(event["location"][1])))
    return pd.DataFrame(rows, columns=["match_id", "team", "opponent", "period", "lane"])


def shots_by_last_entry(shots: pd.DataFrame, entries: pd.DataFrame) -> pd.DataFrame:
    before = entries[[*POSSESSION_KEY, "index", "side"]].rename(columns={"index": "entry_index"})
    merged = pd.merge_asof(
        shots.sort_values("index"),
        before.sort_values("entry_index"),
        left_on="index",
        right_on="entry_index",
        by=POSSESSION_KEY,
        allow_exact_matches=False,
    )
    return merged.assign(side=merged["side"].fillna(NO_ENTRY))


def build_sources() -> dict[str, pd.DataFrame]:
    actions = regular(central_circulation.build_tables()[0])
    attack = final_third_attack.build_tables()
    crossings = with_side(actions[actions["entry"]], "end_lane")
    entries = crossings[crossings["origin_third"] == central_circulation.MIDDLE]
    shots = regular(attack["shots"])
    return {
        "crossings": crossings,
        "touches": with_side(regular(touch_table()), "lane"),
        "final_third_entries": entries,
        "box_entries": with_side(regular(attack["entries"]), "origin_lane"),
        "shots_after_entry": shots_by_last_entry(shots[~shots["penalty"]], entries),
        "xt_added": with_side(regular(attack["xt"]), "origin_lane"),
    }


def cell_totals(sources: dict[str, pd.DataFrame]) -> pd.DataFrame:
    frames = []
    for metric in SHARE_METRICS:
        table = sources[metric]
        grouped = table[table["side"] != NO_ENTRY].groupby(CELL_KEY)
        total = grouped["xt_added"].sum() if metric == "xt_added" else grouped.size()
        frames.append(total.rename("total").reset_index().assign(metric=metric))
    return pd.concat(frames, ignore_index=True)


def shares(cells: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    totals = cells.pivot_table(index=["metric", *keys], columns="side", values="total", aggfunc="sum", fill_value=0.0)
    table = totals[list(SIDES)].stack().rename("total").reset_index()
    table["n"] = table.groupby(["metric", *keys])["total"].transform("sum")
    return table.assign(value=table["total"] / table["n"])


def shot_rates(table: pd.DataFrame) -> pd.DataFrame:
    keys = ["team", "side"]
    entries = table[table["metric"] == "final_third_entries"].set_index(keys)["total"]
    shots = table[table["metric"] == "shots_after_entry"].set_index(keys)["total"]
    rates = pd.DataFrame({"total": shots, "n": entries}).reset_index()
    return rates.assign(metric=RATE_METRIC, value=rates["total"] / rates["n"])


def team_table(cells: pd.DataFrame) -> pd.DataFrame:
    table = shares(cells[cells["opponent"] != TEAM], ["team"])
    return pd.concat([table, shot_rates(table)], ignore_index=True)[["metric", "side", "team", "total", "n", "value"]]


def summary_table(teams: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (metric, side), cell in teams.groupby(["metric", "side"], sort=False):
        own = cell[cell["team"] == TEAM].iloc[0]
        others = cell.loc[cell["team"] != TEAM, "value"]
        rows.append(
            {
                "metric": metric,
                "side": side,
                "total": own["total"],
                "n": own["n"],
                "value": own["value"],
                **{name: others.quantile(quantile) for name, quantile in QUARTILES.items()},
                "rank": int((others > own["value"]).sum()) + 1,
                "ties": int((others == own["value"]).sum()),
                "teams": len(others) + 1,
            }
        )
    return pd.DataFrame(rows)


def match_table(cells: pd.DataFrame) -> pd.DataFrame:
    own = cells[(cells["team"] == TEAM) & cells["metric"].isin(MATCH_METRICS)]
    return shares(own, ["match_id", "opponent"])


def player_table(sources: dict[str, pd.DataFrame]) -> pd.DataFrame:
    frames = []
    for metric in MATCH_METRICS:
        table = sources[metric]
        right = table[(table["team"] == TEAM) & (table["side"] == RIGHT)]
        roles = ["player", "recipient"] if "recipient" in right else ["player"]
        for role in roles:
            counts = right[role].value_counts().rename_axis("player").rename("total").reset_index()
            frames.append(counts.assign(metric=metric, role="made" if role == "player" else "received", n=int(counts["total"].sum())))
    return pd.concat(frames, ignore_index=True)[["metric", "role", "player", "total", "n"]]


def entry_counts(crossings: pd.DataFrame) -> pd.DataFrame:
    own = crossings[crossings["team"] == TEAM]
    middle = own["origin_third"] == central_circulation.MIDDLE
    counts = {
        "from the middle third, open play": own[middle & ~own["restart"]],
        "from the middle third, restarts included (used on page 5)": own[middle],
        "from the middle or own third, restarts included": own,
    }
    return pd.DataFrame(
        [
            {"count": name, "n": len(table), **table["side"].value_counts().reindex(SIDES, fill_value=0).to_dict()}
            for name, table in counts.items()
        ]
    )


def main() -> None:
    sources = build_sources()
    cells = cell_totals(sources)
    teams = team_table(cells)
    teams.to_csv(TEAMS_FILE, index=False)
    summary_table(teams).to_csv(SUMMARY_FILE, index=False)
    match_table(cells).to_csv(MATCHES_FILE, index=False)
    player_table(sources).to_csv(PLAYERS_FILE, index=False)
    entry_counts(sources["crossings"]).to_csv(RECONCILIATION_FILE, index=False)
    pd.DataFrame(DEFINITIONS.items(), columns=["item", "definition"]).to_csv(DEFINITIONS_FILE, index=False)
    print(f"Wrote six lanes_profile files to {PROCESSED_DIR.name}")


if __name__ == "__main__":
    main()
