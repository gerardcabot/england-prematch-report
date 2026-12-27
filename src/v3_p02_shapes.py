import json
from itertools import combinations

import pandas as pd

from build_up import PROCESSED_DIR
from download_data import england_match_ids
from england_positions import MAX_PERIOD, POSITION_ABBREVIATIONS, RAW_DIR, TEAM, formation_label
from final_third_attack_360 import is_open_play_pass
from lineup import REPORT_SHAPES
from report_lineup import LEFT_BACKS, read_lineup

PREFIX = "v3_p02"
FULL_MATCH_PLAYER = "Pickford"


def events_with_shape(match_id: int) -> list[tuple[str | None, dict]]:
    events = json.loads((RAW_DIR / "events" / f"{match_id}.json").read_text(encoding="utf-8"))
    shape = None
    rows = []
    for event in sorted(events, key=lambda e: e["index"]):
        if event["team"]["name"] == TEAM and "tactics" in event:
            shape = formation_label(str(event["tactics"]["formation"]))
        if event["period"] <= MAX_PERIOD:
            rows.append((shape, event))
    return rows


def completed_passes(match_id: int) -> list[dict]:
    rows = events_with_shape(match_id)
    receipts = {
        related: event
        for _, event in rows
        if event["type"]["name"] == "Ball Receipt*" and event["team"]["name"] == TEAM and "ball_receipt" not in event
        for related in event.get("related_events", [])
    }
    passes = []
    for shape, event in rows:
        if event["type"]["name"] != "Pass" or event["team"]["name"] != TEAM or shape not in REPORT_SHAPES:
            continue
        if not is_open_play_pass(event) or "outcome" in event["pass"]:
            continue
        receipt = receipts.get(event["id"])
        passes.append(
            {
                "match_id": match_id,
                "formation": shape,
                "from_slot": POSITION_ABBREVIATIONS[event["position"]["name"]],
                "to_slot": POSITION_ABBREVIATIONS[receipt["position"]["name"]] if receipt else None,
            }
        )
    return passes


def pair_table(passes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for formation, group in passes.groupby("formation"):
        located = group.dropna(subset=["to_slot"])
        counts = located.groupby(["from_slot", "to_slot"]).size()
        pairs = list(combinations(sorted(set(located["from_slot"]) | set(located["to_slot"])), 2))
        for first, second in pairs:
            forth, back = (int(counts.get(pair, 0)) for pair in ((first, second), (second, first)))
            rows.append(
                {
                    "formation": formation,
                    "slot_a": first,
                    "slot_b": second,
                    "a_to_b": forth,
                    "b_to_a": back,
                    "passes": forth + back,
                    "completed_passes": len(group),
                    "without_receiver_position": int(group["to_slot"].isna().sum()),
                    "matches": group["match_id"].nunique(),
                }
            )
    table = pd.DataFrame(rows)
    table["average_pair"] = table.groupby("formation")["passes"].transform("mean")
    table["above_average"] = table["passes"] > table["average_pair"]
    return table.sort_values(["formation", "passes"], ascending=[True, False]).reset_index(drop=True)


def starter_table() -> pd.DataFrame:
    starters, probable = read_lineup("starting_xi"), read_lineup("probable_xi")
    minutes = read_lineup("match_minutes").groupby(["opponent", "player"])["minutes"].sum()
    likely = [*probable["player"].drop_duplicates()]
    likely.insert(likely.index(LEFT_BACKS[0]) + 1, LEFT_BACKS[1])
    others = [player for player in starters["player"].drop_duplicates() if player not in likely]
    rows = []
    for (date, opponent, formation), group in starters.groupby(["match_date", "opponent", "formation"]):
        length = minutes[(opponent, FULL_MATCH_PLAYER)]
        for order, player in enumerate([*likely, *others]):
            played = float(minutes.get((opponent, player), 0.0))
            rows.append(
                {
                    "match_date": date,
                    "opponent": opponent,
                    "formation": formation,
                    "order": order,
                    "player": player,
                    "probable": player in likely,
                    "started": player in set(group["player"]),
                    "minutes": played,
                    "match_length": length,
                    "share": played / length,
                }
            )
    return pd.DataFrame(rows)


def definitions() -> pd.DataFrame:
    rows = {
        "scope": "England's 7 matches, extra time included, penalty shoot-out left out. Shape: the formation StatsBomb gives at each moment.",
        "pass_pairs": "Completed open-play passes between two positions, both directions added. Position, not player: whoever played there. "
        "The receiver's position is the one of the Ball Receipt event linked to the pass.",
        "average_pair": "Mean number of passes over the 55 pairs of positions of the shape. A pair is drawn when it is above it. Own rule.",
        "without_receiver_position": "Completed passes with no linked receipt: counted in completed_passes, in no pair.",
        "starters": "One row per match and player, for every player who started at least one match. started: in the Starting XI. "
        f"share: minutes played / minutes of the match, taken from {FULL_MATCH_PLAYER}, who played them all.",
        "probable": "The eleven of the final, and Trippier as the alternative to Shaw. Rule in src/lineup.py.",
    }
    return pd.DataFrame(rows.items(), columns=["item", "definition"])


def main() -> None:
    passes = pd.DataFrame(row for match_id in england_match_ids() for row in completed_passes(match_id))
    tables = {"pass_pairs": pair_table(passes), "starters": starter_table(), "definitions": definitions()}
    for name, table in tables.items():
        table.to_csv(PROCESSED_DIR / f"{PREFIX}_{name}.csv", index=False)
        print(f"{PREFIX}_{name}.csv: {len(table)} rows")


if __name__ == "__main__":
    main()
