import math

from central_circulation_360 import ACTOR_TOLERANCE


def actor_check(event: dict, frame: dict) -> bool:
    actors = [p for p in frame.get("freeze_frame", []) if p["actor"]]
    if len(actors) != 1 or not actors[0]["teammate"] or "location" not in event:
        return False
    location = actors[0]["location"]
    return math.hypot(location[0] - event["location"][0], location[1] - event["location"][1]) <= ACTOR_TOLERANCE
