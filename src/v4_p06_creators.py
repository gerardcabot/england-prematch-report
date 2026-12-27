import pandas as pd

from build_up import PROCESSED_DIR
from central_circulation_360 import load_match
from v3_p06_shots import PLAYERS_FILE, SHOTS_FILE

PREFIX = "v4_p06"
OPEN_PLAY = "open_play"
PASS_TYPES = {"Corner": "corner", "Free Kick": "free_kick", "Throw-in": "throw_in"}
DEFINITIONS = {
    "scope": "England shots of v3_p06_shots.csv: Euro 2024, periods 1 and 2, no penalties. One row per shot with a key pass.",
    "creator": "Player of the key pass: the last pass before the shot, linked by StatsBomb with shot.key_pass_id.",
    "delivery": "pass.type of the key pass itself: corner, free_kick or throw_in when the pass is the restart; open_play for any other pass.",
    "source": "Source of the shot in v3_p06_shots.csv. A shot can be in the phase of a set piece although its key pass is an open-play pass.",
    "corner, free_kick, throw_in, open_play": "Shots created by the player, by delivery. They add up to created.",
}


def delivery_of(event: dict) -> str:
    kind = event["pass"].get("type", {}).get("name")
    return PASS_TYPES.get(kind, OPEN_PLAY)


def key_pass_rows(shots: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for match_id, part in shots.dropna(subset=["assister"]).groupby("match_id"):
        events = {event["id"]: event for event in load_match(match_id)}
        for shot in part.itertuples():
            key_pass = events[events[shot.event_id]["shot"]["key_pass_id"]]
            rows.append(
                {
                    "match_id": match_id, "opponent": shot.opponent, "minute_label": shot.minute_label, "creator": shot.assister, "shooter": shot.player,
                    "delivery": delivery_of(key_pass), "source": shot.source, "x": key_pass["location"][0], "y": key_pass["location"][1],
                }
            )
    return pd.DataFrame(rows)


def creator_table(passes: pd.DataFrame) -> pd.DataFrame:
    counts = passes.groupby(["creator", "delivery"]).size().unstack(fill_value=0).reindex(columns=[*PASS_TYPES.values(), OPEN_PLAY], fill_value=0)
    counts.insert(0, "created", counts.sum(axis=1))
    return counts.sort_values("created", ascending=False).reset_index().rename_axis(columns=None)


def export() -> pd.DataFrame:
    passes = key_pass_rows(pd.read_csv(SHOTS_FILE))
    creators = creator_table(passes)
    players = pd.read_csv(PLAYERS_FILE).set_index("player")["created"]
    if creators.set_index("creator")["created"].to_dict() != players[players > 0].to_dict():
        raise ValueError("The key passes and the player table of page 6 disagree")
    tables = {"key_passes": passes, "creators": creators, "definitions": pd.DataFrame(DEFINITIONS.items(), columns=["item", "definition"])}
    for name, table in tables.items():
        table.to_csv(PROCESSED_DIR / f"{PREFIX}_{name}.csv", index=False)
    return creators


if __name__ == "__main__":
    print(export().to_string(index=False))
