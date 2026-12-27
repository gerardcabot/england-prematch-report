from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np
import pandas as pd

from build_up import HALFWAY_X, PROCESSED_DIR, load_match, match_teams, split_possessions
from download_data import all_match_ids
from england_positions import TEAM
from final_third_attack import SET_PIECE_PATTERNS, in_box
from possession_style import POSSESSIONS_FILE, REGULAR_PERIODS, controlled_point


@dataclass(frozen=True)
class Rival:
    match_id: int
    stage: str


RIVALS: dict[str, Rival] = {
    "Serbia": Rival(3930163, "group"),
    "Denmark": Rival(3930171, "group"),
    "Slovenia": Rival(3930181, "group"),
    "Slovakia": Rival(3941017, "R16"),
    "Switzerland": Rival(3942227, "QF"),
    "Netherlands": Rival(3942819, "SF"),
    "Spain": Rival(3943043, "final"),
}
RIVAL_NAMES = tuple(RIVALS)
SOLID = "SOLID"
HINT = "HINT"
NONE = "NONE"
BETTER = "worked better"
WORSE = "worked worse"
HIGHER = 1
LOWER = -1
SOLID_MIN = 6
HINT_EXACT = 5
LOO_MIN = 5
TOLERANCE = 1e-12
SHOTS_FILE = PROCESSED_DIR / "final_third_attack_shots.csv"
POSSESSION_KEYS = ["match_id", "team", "period", "possession"]
POSSESSION_COLUMNS = [
    "match_id",
    "team",
    "opponent",
    "stage",
    "period",
    "possession",
    "extra_time",
    "game_state",
    "owned",
    "start_third",
    "start_type",
    "reaches_final_third",
    "reaches_box",
    "ends_in_shot",
    "shots",
    "np_xg",
    "free_kick_won",
    "corner_won",
    "positive_outcome",
]


def first_delivery(part: list[dict]) -> dict | None:
    return next((e for e in part if e["type"]["name"] in ("Pass", "Shot")), None)


def restart_won(following: list[dict] | None, team: str, restart: str) -> bool:
    if following is None:
        return False
    event = first_delivery(following)
    if event is None or event["team"]["name"] != team or event["type"]["name"] != "Pass":
        return False
    if event["pass"].get("type", {}).get("name") != restart:
        return False
    return restart == "Corner" or event["location"][0] >= HALFWAY_X


def possession_flags(match_id: int) -> list[dict]:
    parts: list[list[dict]] = []
    for _, chain in split_possessions(load_match(match_id)):
        for period in sorted({e["period"] for e in chain}):
            parts.append(sorted((e for e in chain if e["period"] == period), key=lambda e: e["index"]))
    rows = []
    for position, part in enumerate(parts):
        team = part[0]["possession_team"]["name"]
        following = parts[position + 1] if position + 1 < len(parts) else None
        if following is not None and following[0]["period"] != part[0]["period"]:
            following = None
        owner_events = [e for e in part if e["team"]["name"] == team]
        points = [p for p in (controlled_point(e) for e in owner_events) if p is not None]
        fouled = any(e["type"]["name"] == "Foul Won" and e["location"][0] >= HALFWAY_X for e in owner_events)
        rows.append(
            {
                "match_id": match_id,
                "team": team,
                "period": part[0]["period"],
                "possession": part[0]["possession"],
                "reaches_box": any(in_box(p) for p in points),
                "free_kick_won": fouled or restart_won(following, team, "Free Kick"),
                "corner_won": restart_won(following, team, "Corner"),
            }
        )
    return rows


@lru_cache(maxsize=1)
def all_possessions() -> pd.DataFrame:
    base = pd.read_csv(POSSESSIONS_FILE).rename(columns={"play_pattern": "start_type"})
    flags = pd.DataFrame([row for match_id in all_match_ids() for row in possession_flags(match_id)])
    table = base.merge(flags, on=POSSESSION_KEYS, how="left", validate="one_to_one")
    table["owned"] = True
    shots = pd.read_csv(SHOTS_FILE)
    shots = shots[~shots["penalty"]]
    totals = shots.groupby(POSSESSION_KEYS, as_index=False).agg(
        opponent=("opponent", "first"),
        stage=("stage", "first"),
        extra_time=("extra_time", "first"),
        game_state=("game_state", "first"),
        start_type=("play_pattern", "first"),
        shots=("xg", "size"),
        np_xg=("xg", "sum"),
    )
    table = table.drop(columns=["np_xg", "ends_in_shot"]).merge(
        totals[POSSESSION_KEYS + ["shots", "np_xg"]], on=POSSESSION_KEYS, how="left"
    )
    orphans = totals.merge(table[POSSESSION_KEYS], on=POSSESSION_KEYS, how="left", indicator=True)
    orphans = orphans[orphans["_merge"] == "left_only"].drop(columns="_merge")
    orphans = orphans.assign(
        owned=False,
        start_third=None,
        reaches_final_third=False,
        reaches_box=False,
        free_kick_won=False,
        corner_won=False,
    )
    table = pd.concat([table, orphans], ignore_index=True)
    table["shots"] = table["shots"].fillna(0).astype(int)
    table["np_xg"] = table["np_xg"].fillna(0.0)
    table["ends_in_shot"] = table["owned"] & (table["shots"] > 0)
    table["positive_outcome"] = table["owned"] & (
        table["ends_in_shot"] | table["free_kick_won"].astype(bool) | table["corner_won"].astype(bool)
    )
    for column in ("owned", "reaches_final_third", "reaches_box", "free_kick_won", "corner_won"):
        table[column] = table[column].astype(bool)
    return table[POSSESSION_COLUMNS].sort_values(["match_id", "period", "possession", "team"], ignore_index=True)


def load_possessions(include_extra_time: bool = False, exclude_set_pieces: bool = True) -> pd.DataFrame:
    table = all_possessions()
    if not include_extra_time:
        table = table[table["period"].isin(REGULAR_PERIODS)]
    if exclude_set_pieces:
        table = table[~(table["owned"] & table["start_type"].isin(SET_PIECE_PATTERNS))]
    return table.reset_index(drop=True)


def match_team_index() -> pd.MultiIndex:
    teams = match_teams()
    return pd.MultiIndex.from_tuples(
        [(match_id, team) for match_id in all_match_ids() for team in teams[match_id]], names=["match_id", "team"]
    )


def per_match(
    table: pd.DataFrame, metric: str, numerator: str, direction: int, denominator: str | None = None
) -> pd.DataFrame:
    values = pd.DataFrame(
        {
            "match_id": table["match_id"],
            "team": table["team"],
            "numerator": table[numerator].astype(float),
            "denominator": table["owned"].astype(float) if denominator is None else table[denominator].astype(float),
        }
    )
    totals = values.groupby(["match_id", "team"])[["numerator", "denominator"]].sum()
    out = totals.reindex(match_team_index(), fill_value=0.0).reset_index()
    out["metric"] = metric
    out["direction"] = direction
    return out


def ratio(numerator: np.ndarray | float, denominator: np.ndarray | float) -> np.ndarray:
    num, den = np.asarray(numerator, dtype=float), np.asarray(denominator, dtype=float)
    return np.divide(num, den, out=np.full(np.broadcast(num, den).shape, np.nan), where=den != 0)


def check_direction(data: pd.DataFrame) -> int:
    directions = data["direction"].unique()
    if len(directions) != 1 or directions[0] not in (HIGHER, LOWER):
        raise ValueError(f"direction must be a single {HIGHER} or {LOWER}: {directions}")
    return int(directions[0])


@lru_cache(maxsize=1)
def rival_matches() -> dict[str, tuple[int, ...]]:
    teams = match_teams()
    return {
        rival: tuple(sorted(match_id for match_id in all_match_ids() if rival in teams[match_id]))
        for rival in RIVAL_NAMES
    }


@lru_cache(maxsize=1)
def relabellings() -> np.ndarray:
    sizes = [len(rival_matches()[rival]) for rival in RIVAL_NAMES]
    return np.array(list(product(*(range(size) for size in sizes))), dtype=np.int16)


def observed_labelling() -> np.ndarray:
    return np.array([[rival_matches()[rival].index(RIVALS[rival].match_id) for rival in RIVAL_NAMES]])


def choice_differences(data: pd.DataFrame) -> list[np.ndarray]:
    totals = data.groupby(["team", "match_id"])[["numerator", "denominator"]].sum()
    out = []
    for rival in RIVAL_NAMES:
        keys = pd.MultiIndex.from_tuples([(rival, match_id) for match_id in rival_matches()[rival]])
        values = totals.reindex(keys, fill_value=0.0)
        num, den = values["numerator"].to_numpy(), values["denominator"].to_numpy()
        other_den = den.sum() - den
        out.append(ratio(num, den) - ratio(num.sum() - num, np.where(np.abs(other_den) < TOLERANCE, 0.0, other_den)))
    return out


def labelled_differences(data: pd.DataFrame, labellings: np.ndarray) -> np.ndarray:
    return np.column_stack([values[labellings[:, i]] for i, values in enumerate(choice_differences(data))])


def mean_of_rows(differences: np.ndarray) -> np.ndarray:
    valid = ~np.isnan(differences)
    return ratio(np.where(valid, differences, 0.0).sum(axis=1), valid.sum(axis=1))


def judge_side(favourable: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = ~np.isnan(favourable)
    filled = np.where(valid, favourable, 0.0)
    positive = filled > TOLERANCE
    k = positive.sum(axis=1)
    count = valid.sum(axis=1)
    loo_mean = ratio(filled.sum(axis=1, keepdims=True) - filled, count[:, None] - 1)
    loo_k = k[:, None] - positive
    robust = np.where(valid, (loo_mean > TOLERANCE) & (loo_k >= LOO_MIN), True).all(axis=1)
    solid = (k >= SOLID_MIN) & robust
    hint = ((k == HINT_EXACT) | (k >= SOLID_MIN)) & ~solid
    return solid, hint


def compare_rivals(rows: pd.DataFrame) -> pd.DataFrame:
    teams = match_teams()
    england_matches = [match_id for match_id, sides in teams.items() if TEAM in sides]
    out = []
    for metric, data in rows.groupby("metric", sort=False):
        direction = check_direction(data)
        totals = data.groupby(["team", "match_id"])[["numerator", "denominator"]].sum()
        allowed = [totals.reindex([(r, RIVALS[r].match_id)], fill_value=0.0) for r in RIVAL_NAMES]
        allowed_num = sum(float(a["numerator"].iloc[0]) for a in allowed)
        allowed_den = sum(float(a["denominator"].iloc[0]) for a in allowed)
        without = data[~data["match_id"].isin(england_matches)].groupby("team")[["numerator", "denominator"]].sum()
        without = without[without["denominator"] != 0]
        field = without["numerator"] / without["denominator"]
        for rival, info in RIVALS.items():
            own = totals.loc[rival] if rival in totals.index.get_level_values(0) else totals.iloc[0:0]
            versus = own[own.index == info.match_id]
            other = own[own.index != info.match_id]
            num, den = versus["numerator"].sum(), versus["denominator"].sum()
            other_num, other_den = other["numerator"].sum(), other["denominator"].sum()
            value, other_value = float(ratio(num, den)), float(ratio(other_num, other_den))
            out.append(
                {
                    "metric": metric,
                    "direction": direction,
                    "rival": rival,
                    "stage": info.stage,
                    "match_id": info.match_id,
                    "value_vs_england": value,
                    "numerator_vs_england": num,
                    "n_vs_england": den,
                    "value_other": other_value,
                    "numerator_other": other_num,
                    "n_other": other_den,
                    "n_other_matches": len(rival_matches()[rival]) - 1,
                    "difference": value - other_value,
                    "favourable_difference": direction * (value - other_value),
                    "england_allowed": float(ratio(allowed_num, allowed_den)),
                    "n_england_allowed": allowed_den,
                    "teams_mean": field.mean(),
                    "teams_median": field.median(),
                    "n_teams": len(field),
                }
            )
    return pd.DataFrame(out)


def chance_p(data: pd.DataFrame) -> float:
    statistic = mean_of_rows(labelled_differences(data, relabellings()))
    observed = mean_of_rows(labelled_differences(data, observed_labelling()))[0]
    if np.isnan(observed):
        return float("nan")
    usable = statistic[~np.isnan(statistic)]
    return float((np.abs(usable) >= abs(observed) - TOLERANCE).mean())


def verdict(comparison: pd.DataFrame, rows: pd.DataFrame | None = None) -> pd.DataFrame:
    out = []
    for metric, data in comparison.groupby("metric", sort=False):
        ordered = data.set_index("rival").reindex(list(RIVAL_NAMES))
        favourable = ordered["favourable_difference"].to_numpy(dtype=float)[None, :]
        valid = ~np.isnan(favourable[0])
        k_better = int((favourable[0][valid] > TOLERANCE).sum())
        k_worse = int((favourable[0][valid] < -TOLERANCE).sum())
        label, side = NONE, None
        for sign, name in ((1, BETTER), (-1, WORSE)):
            solid, hint = judge_side(sign * favourable)
            if solid[0] or hint[0]:
                label, side = (SOLID if solid[0] else HINT), name
        row = {
            "metric": metric,
            "label": label,
            "side": side,
            "k_better": k_better,
            "k_worse": k_worse,
            "n_rivals": int(valid.sum()),
            "missing": "|".join(r for r, ok in zip(RIVAL_NAMES, valid) if not ok),
            "mean_difference": float(mean_of_rows(ordered["difference"].to_numpy(dtype=float)[None, :])[0]),
        }
        if rows is not None:
            row["p_chance"] = chance_p(rows[rows["metric"] == metric])
        out.append(row)
    return pd.DataFrame(out)


def block_chance(rows: pd.DataFrame) -> pd.DataFrame:
    every, observed = relabellings(), observed_labelling()
    keys = [(label, side) for label in (SOLID, HINT) for side in (BETTER, WORSE)]
    null = {key: np.zeros(len(every), dtype=int) for key in keys}
    seen = {key: 0 for key in keys}
    metrics = 0
    for _, data in rows.groupby("metric", sort=False):
        direction = check_direction(data)
        metrics += 1
        for labellings, store in ((every, null), (observed, seen)):
            differences = direction * labelled_differences(data, labellings)
            for sign, side in ((1, BETTER), (-1, WORSE)):
                solid, hint = judge_side(sign * differences)
                for label, mask in ((SOLID, solid), (HINT, hint)):
                    store[(label, side)] = store[(label, side)] + (mask if store is null else int(mask[0]))
    groups = {f"{label} | {side}": [(label, side)] for label, side in keys}
    groups |= {f"{label} | both": [(label, BETTER), (label, WORSE)] for label in (SOLID, HINT)}
    groups["SOLID or HINT | both"] = keys
    out = []
    for name, members in groups.items():
        total = sum(null[key] for key in members)
        count = sum(seen[key] for key in members)
        out.append(
            {
                "group": name,
                "n_metrics": metrics,
                "observed": count,
                "expected_by_chance": float(total.mean()),
                "share_relabellings_at_least_observed": float((total >= count).mean()),
            }
        )
    return pd.DataFrame(out)
