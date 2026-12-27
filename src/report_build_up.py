from collections.abc import Callable

import numpy as np
import pandas as pd

import build_up as bu

STATSBOMB_LONG_YARDS = 35.0
RULES: dict[str, Callable[[float, str], bool]] = {
    "wyscout": bu.is_long_wyscout,
    "statsbomb_35yd": lambda length, height: length >= STATSBOMB_LONG_YARDS,
    "opta_32m": lambda length, height: bu.is_long_opta(length),
}
Metric = tuple[str, str, Callable[[pd.DataFrame], tuple[float, int]]]


def with_rule(possessions: pd.DataFrame, rule: str) -> pd.DataFrame:
    data = possessions.copy()
    has_pass = data["first_pass_id"].notna()
    long = pd.Series(
        [bool(present) and RULES[rule](length, height) for present, length, height in zip(has_pass, data["first_pass_length"], data["first_pass_height"])],
        index=data.index,
    )
    data["long"] = long
    data["first_pass_class"] = np.where(has_pass, np.where(long, "long", "short"), None)
    return data


def share(data: pd.DataFrame, column: pd.Series) -> tuple[float, int]:
    return float(column.astype(float).sum()), len(data)


def passes(data: pd.DataFrame) -> pd.DataFrame:
    return data[data["first_pass_class"].notna()]


def longs(data: pd.DataFrame) -> pd.DataFrame:
    return data[data["first_pass_class"] == "long"]


def shorts(data: pd.DataFrame) -> pd.DataFrame:
    return data[data["first_pass_class"] == "short"]


def rate(subset: Callable[[pd.DataFrame], pd.DataFrame], column: Callable[[pd.DataFrame], pd.Series]) -> Callable[[pd.DataFrame], tuple[float, int]]:
    def compute(data: pd.DataFrame) -> tuple[float, int]:
        chosen = subset(data)
        return share(chosen, column(chosen))

    return compute


def goal_kicks(data: pd.DataFrame) -> pd.DataFrame:
    return passes(data[data["start_type"] == "goal_kick"])


def contests(data: pd.DataFrame) -> pd.DataFrame:
    chosen = longs(data)
    return chosen[chosen["first_pass_aerial_contest"].fillna(False).astype(bool)]


def metrics() -> list[Metric]:
    rows: list[Metric] = [
        ("first_pass_long", "pct", rate(passes, lambda d: d["long"])),
        ("goal_kick_long", "pct", rate(goal_kicks, lambda d: d["long"])),
        ("long_to_right_lane", "pct", rate(longs, lambda d: d["first_pass_end_lane"] == "right")),
        ("long_aerial_won_of_contests", "pct", rate(contests, lambda d: d["first_pass_aerial_won"].astype(bool))),
        ("long_recovery", "pct", rate(longs, lambda d: d["first_pass_won"].astype(bool))),
        ("short_reach_final", "pct", rate(shorts, lambda d: d["reached_final_third"])),
        ("short_xg_per_build_up", "mean", rate(shorts, lambda d: d["xg"])),
        ("lost_own_third_all_build_ups", "pct", rate(lambda d: d, lambda d: d["lost_own_third"])),
        ("lost_own_third_with_first_pass", "pct", rate(passes, lambda d: d["lost_own_third"])),
        ("lost_own_third_after_short", "pct", rate(shorts, lambda d: d["lost_own_third"])),
        ("lost_own_third_after_long", "pct", rate(longs, lambda d: d["lost_own_third"])),
    ]
    for lane in bu.LANES:
        in_lane = lambda d, lane=lane: shorts(d)[shorts(d)["first_pass_end_lane"] == lane]
        rows += [
            (f"short_lane_share_{lane}", "pct", rate(shorts, lambda d, lane=lane: d["first_pass_end_lane"] == lane)),
            (f"short_lane_completion_{lane}", "pct", rate(in_lane, lambda d: d["first_pass_complete"].astype(bool))),
            (f"short_lane_lost_own_third_{lane}", "pct", rate(in_lane, lambda d: d["lost_own_third"])),
        ]
    rows += [
        (f"winning_{name}", "pct", rate(subset, column))
        for name, subset, column in (
            ("long_share", lambda d: passes(d[d["game_state"] == "winning"]), lambda d: d["long"]),
            ("lost_own_third", lambda d: passes(d[d["game_state"] == "winning"]), lambda d: d["lost_own_third"]),
        )
    ]
    return rows


def value_of(kind: str, total: float, n: int) -> float:
    if not n:
        return np.nan
    return total / n * (100 if kind == "pct" else 1)
