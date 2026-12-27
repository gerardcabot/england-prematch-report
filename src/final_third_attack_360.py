import math


from central_circulation_360 import (
    ACTOR_TOLERANCE,
)
from possession_style import RESTART_PASS_TYPES


GOAL_POSTS = ((120.0, 36.0), (120.0, 44.0))
KEEPER_POSITION = "Goalkeeper"


def is_open_play_pass(event: dict) -> bool:
    return event["pass"].get("type", {}).get("name") not in RESTART_PASS_TYPES


def frame_has_valid_perspective(event: dict, frame: dict) -> bool:
    actors = [p for p in frame.get("freeze_frame", []) if p["actor"]]
    if len(actors) != 1 or not actors[0]["teammate"]:
        return False
    return math.hypot(actors[0]["location"][0] - event["location"][0], actors[0]["location"][1] - event["location"][1]) <= ACTOR_TOLERANCE


def triangle_contains(point: tuple[float, float], apex: tuple[float, float]) -> bool:
    a, b = GOAL_POSTS

    def side(p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]) -> float:
        return (p[0] - r[0]) * (q[1] - r[1]) - (q[0] - r[0]) * (p[1] - r[1])

    d1, d2, d3 = side(point, apex, a), side(point, a, b), side(point, b, apex)
    has_negative = d1 < 0 or d2 < 0 or d3 < 0
    has_positive = d1 > 0 or d2 > 0 or d3 > 0
    return not (has_negative and has_positive)
