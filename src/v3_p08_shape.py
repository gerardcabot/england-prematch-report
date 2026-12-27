from itertools import combinations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from attacking_transition_360 import actor_check
from build_up import (
    METRES_PER_YARD,
    PROCESSED_DIR,
    load_frames,
    load_match,
    match_teams,
    visible_polygon,
)
from defensive_block import is_set_piece_against
from download_data import all_match_ids
from england_positions import TEAM, formation_label
from possession_style import REGULAR_PERIODS, is_restart_pass, third_of

FILE_PREFIX = "v3_p08_shape"
OUTFIELD = 10
PITCH = np.array([120.0, 80.0])
LINES = 3
RESTARTS = 30
MAX_ITERATIONS = 60
SEED = 7
BALL_THIRD = "middle"
BACK_THREE_START = "3"
BACK_FOUR, BACK_THREE = "back four", "back three"
OTHER_TEAMS = "other 23"
PARTITIONS = list(combinations(range(1, OUTFIELD), LINES - 1))
DEFINITIONS = {
    "scope": "Euro 2024, periods 1 and 2. Opponent open-play passes in their own possession that start in the middle third; "
    "restarts and possessions from corners and free kicks left out. Reference: the other 23 teams, without their matches against England.",
    "complete": "Frame of the pass showing exactly 10 outfield players of the defending team. Teams with ten men can never be complete.",
    "x, y": "England's view, yards on the 120 x 80 StatsBomb pitch: own goal at x = 0, England's left at y = 0. Other teams are turned the same way.",
    "roles": "Ten mean positions. In each frame every player goes to one position (least total squared distance after centring the team); "
    "means are refitted until stable. They are calculated roles, not players.",
    "back": "First digit of the formation coded by StatsBomb at that moment: 3 is back three, anything else is back four.",
    "odd_v_even_possessions_gap_m": "Mean distance between the ten positions of the two halves of the frames, both centred.",
    "lines_of_the_mean_positions, lines_in_n_of_frames": "Players per line, from the back: split of the ten depths in three lines with the smallest "
    "squared distances. Own rule. The first is applied to the ten mean positions, the second to every frame (three most common).",
    "mean_depth_*": "Mean x in yards of the ten positions, ordered from the back.",
}


def line_counts(depths: np.ndarray) -> tuple[int, int, int]:
    ordered = np.sort(depths)
    costs = [
        sum(float(((part - part.mean()) ** 2).sum()) for part in np.split(ordered, cut))
        for cut in PARTITIONS
    ]
    first, second = PARTITIONS[int(np.argmin(costs))]
    return first, second - first, OUTFIELD - second


def collect() -> pd.DataFrame:
    rows = []
    teams = match_teams()
    for match_id in all_match_ids():
        frames = load_frames(match_id)
        shapes: dict[str, str | None] = {}
        for event in load_match(match_id):
            owner = event["team"]["name"]
            if "tactics" in event:
                shapes[owner] = formation_label(str(event["tactics"]["formation"]))
            if event["type"]["name"] != "Pass" or event["period"] not in REGULAR_PERIODS or is_restart_pass(event):
                continue
            defending = next(team for team in teams[match_id] if team != owner)
            if owner != event["possession_team"]["name"] or is_set_piece_against(event, defending):
                continue
            if third_of(event["location"][0]) != BALL_THIRD:
                continue
            frame = frames.get(event["id"])
            usable = frame is not None and actor_check(event, frame) and visible_polygon(frame) is not None
            players = [p["location"] for p in frame["freeze_frame"] if not p["teammate"] and not p["keeper"]] if usable else []
            points = PITCH - np.array(players, dtype=float).reshape(-1, 2)
            back = BACK_THREE if (shapes.get(defending) or "").startswith(BACK_THREE_START) else BACK_FOUR
            rows.append(
                {
                    "match_id": match_id, "team": defending, "opponent": owner, "possession": event["possession"], "back": back,
                    "usable": usable, "complete": len(points) == OUTFIELD, "points": points,
                }
            )
    return pd.DataFrame(rows)


def coverage_table(data: pd.DataFrame) -> pd.DataFrame:
    own = data[data["team"] == TEAM]
    scopes = [(TEAM, own), (OTHER_TEAMS, data[(data["team"] != TEAM) & (data["opponent"] != TEAM)])]
    scopes += [(f"{TEAM} v {name}", group) for name, group in own.groupby("opponent", sort=False)]
    return pd.DataFrame(
        [
            {
                "scope": scope, "opponent_passes": len(group), "with_frame": int(group["usable"].sum()),
                "complete": int(group["complete"].sum()), "complete_share": group["complete"].mean(),
            }
            for scope, group in scopes
        ]
    )


def assign_roles(clouds: np.ndarray, template: np.ndarray) -> tuple[np.ndarray, float]:
    distances = ((clouds[:, :, None, :] - template[None, None, :, :]) ** 2).sum(axis=3)
    ordered = np.empty_like(clouds)
    cost = 0.0
    for index, matrix in enumerate(distances):
        players, roles = linear_sum_assignment(matrix)
        ordered[index, roles] = clouds[index, players]
        cost += float(matrix[players, roles].sum())
    return ordered, cost / len(clouds)


def fit_template(clouds: np.ndarray, restarts: int = RESTARTS) -> tuple[np.ndarray, np.ndarray, float]:
    generator = np.random.default_rng(SEED)
    best: tuple[np.ndarray, np.ndarray, float] | None = None
    for start in generator.choice(len(clouds), size=min(restarts, len(clouds)), replace=False):
        template, previous = clouds[start], np.inf
        for _ in range(MAX_ITERATIONS):
            ordered, cost = assign_roles(clouds, template)
            template = ordered.mean(axis=0)
            if previous - cost < 1e-6:
                break
            previous = cost
        if best is None or cost < best[2]:
            best = template, ordered, cost
    if best is None:
        raise ValueError("No frames to fit")
    return best


def centred(part: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    clouds = np.stack(part["points"].to_list())
    centres = clouds.mean(axis=1, keepdims=True)
    return clouds - centres, centres[:, 0, :]


def template_gap(first: np.ndarray, second: np.ndarray) -> float:
    ordered, _ = assign_roles(first[None], second)
    return float(np.sqrt(((ordered[0] - second) ** 2).sum(axis=1)).mean()) * METRES_PER_YARD


def role_rows(scope: str, back: str, part: pd.DataFrame) -> list[dict]:
    clouds, centres = centred(part)
    template, ordered, _ = fit_template(clouds)
    positions, spread = template + centres.mean(axis=0), ordered.std(axis=0)
    order = np.argsort(positions[:, 0])
    return [
        {
            "scope": scope, "back": back, "frames": len(part), "matches": part["match_id"].nunique(), "depth_order": rank + 1,
            "x": positions[role, 0], "y": positions[role, 1], "sd_x": spread[role, 0], "sd_y": spread[role, 1],
        }
        for rank, role in enumerate(order)
    ]


def role_table(block: pd.DataFrame) -> pd.DataFrame:
    own = block[block["team"] == TEAM]
    others = block[(block["team"] != TEAM) & (block["opponent"] != TEAM)]
    return pd.DataFrame(
        [row for scope, part in ((TEAM, own), (OTHER_TEAMS, others)) for back, group in part.groupby("back") for row in role_rows(scope, str(back), group)]
    )


def lines_text(depths: np.ndarray) -> str:
    return "-".join(str(count) for count in line_counts(depths))


def reliability_table(block: pd.DataFrame, roles: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for back, group in block[block["team"] == TEAM].groupby("back"):
        odd = group["possession"] % 2 == 1
        halves = [fit_template(centred(group[odd == side])[0])[0] for side in (True, False)]
        depths = roles[(roles["scope"] == TEAM) & (roles["back"] == back)]["x"].to_numpy()
        lines = group["points"].map(lambda points: lines_text(points[:, 0])).value_counts(normalize=True)
        checks = {
            "odd_v_even_possessions_gap_m": f"{template_gap(*halves):.2f}",
            "lines_of_the_mean_positions": lines_text(depths),
            **{f"lines_in_{share:.0%}_of_frames": name for name, share in lines.head(3).items()},
            **{f"mean_depth_{rank}": f"{depth:.1f}" for rank, depth in enumerate(depths, start=1)},
        }
        rows += [{"back": back, "frames": len(group), "check": check, "result": result} for check, result in checks.items()]
    return pd.DataFrame(rows)


def export() -> dict[str, pd.DataFrame]:
    data = collect()
    block = data[data["complete"]]
    roles = role_table(block)
    outputs = {
        "roles": roles,
        "coverage": coverage_table(data),
        "reliability": reliability_table(block, roles),
        "definitions": pd.DataFrame(DEFINITIONS.items(), columns=["item", "definition"]),
    }
    for name, table in outputs.items():
        table.to_csv(PROCESSED_DIR / f"{FILE_PREFIX}_{name}.csv", index=False)
    return outputs


if __name__ == "__main__":
    for name, table in export().items():
        if name != "definitions":
            print(table.to_string())
