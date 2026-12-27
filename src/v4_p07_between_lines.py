from dataclasses import asdict

import pandas as pd

from build_up import PROCESSED_DIR
from central_circulation_360 import BETWEEN_MAIN_MIN, NEIGHBOUR_RADIUS, RECEIPT_X_RANGE
from england_positions import TEAM
from labels import label_metric
from players_common import REGULAR_PERIODS

PREFIX = "v4_p07_between_lines"
METRIC = "between_lines_receipt_share"
RECEIPTS_FILE = PROCESSED_DIR / "central_circulation_360_receipts.csv"
PUBLISHED_FILE = PROCESSED_DIR / "central_circulation_360_summary.csv"
NODES_FILE = PROCESSED_DIR / "v3_p07_nodes.csv"
KEYS = ["team", "opponent", "match_id"]
DEFINITIONS = {
    METRIC: f"Completed open-play receipts with {RECEIPT_X_RANGE[0]:.0f} <= x < {RECEIPT_X_RANGE[1]:.0f} whose 360 frame shows {BETWEEN_MAIN_MIN} or more opponents "
    f"ahead and {BETWEEN_MAIN_MIN} or more behind within {NEIGHBOUR_RADIUS:.0f} yards, out of the receipts of that zone with a usable frame. "
    "Rule of central_circulation_360.",
    "scope": "Euro 2024, periods 1 and 2 (normal time). The other 23 teams are counted without their matches against England.",
    "median, q1, q3": "Quartiles of the values of the other 23 teams.",
    "rank": "1 is the highest value of the 24 teams.",
    "label and gates": "Rule of src/labels.py, the same as report_labels.csv.",
}


def match_rows(receipts: pd.DataFrame) -> pd.DataFrame:
    kept = receipts[receipts["period"].isin(REGULAR_PERIODS) & receipts["has_frame"] & (receipts["opponent"] != TEAM)]
    return kept.groupby(KEYS)["between_lines_main"].agg(total="sum", n="size").reset_index()


def export() -> pd.DataFrame:
    matches = match_rows(pd.read_csv(RECEIPTS_FILE))
    teams = matches.groupby("team")[["total", "n"]].sum().assign(value=lambda rows: rows["total"] / rows["n"])
    nodes = pd.read_csv(NODES_FILE)
    published = pd.read_csv(PUBLISHED_FILE).query("split_value == 'regular_time' and team == @TEAM and metric == 'f_share_between_lines_main'").iloc[0]
    if teams.loc[TEAM, "total"] != nodes["between_lines"].sum() or teams.loc[TEAM, "n"] != published["n"] or abs(teams.loc[TEAM, "value"] - published["value"]) > 1e-9:
        raise ValueError("The team count disagrees with the players of page 7 or with central_circulation_360_summary.csv")
    rows = matches.rename(columns={"team": "unit"})
    checks = asdict(label_metric(rows[rows["unit"] == TEAM], rows[rows["unit"] != TEAM]))
    summary = pd.DataFrame(
        [{"metric": METRIC, "total": teams.loc[TEAM, "total"], "rank": int((teams["value"] > teams.loc[TEAM, "value"]).sum()) + 1, "teams": len(teams), **checks}]
    ).dropna(axis=1)
    tables = {"teams": teams.reset_index(), "summary": summary, "definitions": pd.DataFrame(DEFINITIONS.items(), columns=["item", "definition"])}
    for name, table in tables.items():
        table.to_csv(PROCESSED_DIR / f"{PREFIX}_{name}.csv", index=False)
    return summary


if __name__ == "__main__":
    print(export().T.to_string())
