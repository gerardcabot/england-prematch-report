import pandas as pd

from build_up import PROCESSED_DIR

MAIN_SHAPE = "4-2-3-1"
SWAPPED = {"Bellingham": ("LW", "CAM"), "Foden": ("CAM", "LW")}
LEFT_BACKS = ("Shaw", "Trippier")
WITH_BALL = "in"
WITHOUT_BALL = "out"
CONTENTS = {WITH_BALL: "open-play passes and completed receipts", WITHOUT_BALL: "defensive actions"}


def read_lineup(name: str) -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / f"lineup_{name}.csv")


def slot_places(slots: pd.DataFrame, shape: str, phase: str) -> pd.DataFrame:
    table = slots[(slots["formation"] == shape) & (slots["phase"] == phase)]
    if set(table["content"]) != {CONTENTS[phase]}:
        raise ValueError(f"The positions of phase {phase} in {shape} are not {CONTENTS[phase]}")
    return table


def usual_eleven(probable: pd.DataFrame) -> pd.DataFrame:
    usual = {player: slot for player, (_, slot) in SWAPPED.items()}
    return probable.assign(slot=probable["player"].map(usual).fillna(probable["slot"]))


def named_places(eleven: pd.DataFrame, slots: pd.DataFrame, shape: str) -> pd.DataFrame:
    table = slot_places(slots, shape, WITH_BALL).merge(eleven[["slot", "player"]], on="slot", validate="one_to_one")
    if len(table) != len(eleven):
        raise ValueError(f"Some positions of {shape} have no actions")
    others = table[(table["main_player"] != table["player"]) & ~table["player"].isin(LEFT_BACKS)]
    if len(others):
        raise ValueError(f"Not the main player of the position in {shape}: {', '.join(others['player'])}")
    return table
