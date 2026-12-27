from typing import NamedTuple

from attacking_transition import live_elapsed
from build_up import FINAL_THIRD_X, timestamp_seconds
from defensive_transition import BALL_DROP, MAIN_SHOT_WINDOW, advance_of, break_of
from possession_style import STOPPAGE_TYPES, is_restart_pass, shots_summary
from set_pieces import BOX_X, BOX_Y, PITCH_LENGTH, end_point, opponent_controls, phase_of

SET_PIECE_CAP = 14.0
SHORT_CORNER_YARDS = 15.0
CROSS_WINDOW = 8.0
REACH_THIRD_SECONDS = 15.0
PITCH_WIDTH = 80.0
POST_Y = (36.0, 44.0)
SIX_YARD_X = 114.0
SIX_YARD_Y = (30.0, 50.0)
ALWAYS_TOUCH = frozenset(
    {"Pass", "Clearance", "Shot", "Block", "Interception", "Miscontrol", "Dribble", "Dispossessed", "Own Goal Against"}
)
ONE_TOUCH_KINDS = frozenset({"Pass", "Shot", "Miscontrol", "Clearance"})
OFF_BALL_KINDS = frozenset({"Duel", "Pressure", "Goal Keeper", "Dribbled Past", "Foul Committed", "Foul Won"})
KEEPER_TOUCHES = frozenset(
    {"Punch", "Collected", "Smother", "Keeper Sweeper", "Save", "Shot Saved", "Shot Saved Off Target", "Shot Saved to Post"}
)
KEEPER_HOLDS = frozenset({"Collected", "Smother", "Keeper Sweeper"})
WON_5050 = frozenset({"Won", "Success To Team"})
WON_INTERCEPTIONS = frozenset({"Won", "Success In Play", "Success Out"})
IN_PLAY_INTERCEPTIONS = frozenset({"Won", "Success In Play"})
STOPPED_SHOTS = frozenset({"Blocked", "Saved", "Saved Off Target", "Saved to Post"})
OUT_RESTARTS = frozenset({"Corner", "Throw-in", "Goal Kick"})


class Phase(NamedTuple):
    end_reason: str
    end_seconds: float
    events: list[dict]
    shots: list[dict]
    end_position: int | None


class DeliveryZone(NamedTuple):
    post: str
    depth: str


class Contact(NamedTuple):
    side: str
    player: str | None
    kind: str
    aerial: bool
    attack_location: tuple[float, float] | None
    seconds: float
    position: int


class OpponentBreak(NamedTuple):
    control_position: int
    shot_20s: bool
    np_xg_20s: float
    reach_defensive_third_15s: bool | None


def seconds_since(event: dict, start: dict) -> float:
    return round(timestamp_seconds(event) - timestamp_seconds(start), 3)


def terminal_position(events: list[dict], position: int) -> int | None:
    for last in range(position + 1, len(events)):
        if events[last]["period"] != events[position]["period"]:
            return None
        if phase_of(events[position : last + 1], 0)[0] != "period_end":
            return last
    return None


def capped_phase(events: list[dict], position: int) -> Phase:
    start = events[position]
    reason, seconds, shots = phase_of(events, position)
    shots = [
        shot
        for shot in shots
        if shot["shot"]["type"]["name"] != "Penalty" and seconds_since(shot, start) <= SET_PIECE_CAP
    ]
    seconds = round(seconds, 3)
    goal_counted = reason == "goal" and any(shot["shot"]["outcome"]["name"] == "Goal" for shot in shots)
    capped = seconds > SET_PIECE_CAP and not goal_counted
    end = None if capped else terminal_position(events, position)
    stop = len(events) if end is None else end + (reason == "goal")
    inside = [
        event
        for event in events[position:stop]
        if event["period"] == start["period"] and seconds_since(event, start) <= SET_PIECE_CAP
    ]
    if capped:
        return Phase("time_cap", SET_PIECE_CAP, inside, shots, None)
    return Phase(reason, seconds, inside, shots, end)


def is_short_corner(event: dict) -> bool:
    if event["type"]["name"] != "Pass" or event["pass"].get("type", {}).get("name") != "Corner":
        return False
    return event["pass"]["height"]["name"] == "Ground Pass" or event["pass"]["length"] < SHORT_CORNER_YARDS


def delivered_to_box(event: dict) -> bool:
    end = end_point(event)
    return end is not None and end[0] >= BOX_X and BOX_Y[0] <= end[1] <= BOX_Y[1]


def delivery_zone(event: dict) -> DeliveryZone | None:
    if not delivered_to_box(event):
        return None
    x, y = end_point(event)[:2]
    if event["location"][1] >= PITCH_WIDTH / 2:
        y = PITCH_WIDTH - y
    post = "near" if y < POST_Y[0] else "far" if y > POST_Y[1] else "central"
    six_yard = x >= SIX_YARD_X and SIX_YARD_Y[0] <= y <= SIX_YARD_Y[1]
    return DeliveryZone(post, "six_yard" if six_yard else "beyond")


def delivery_position(events: list[dict], position: int) -> int | None:
    start = events[position]
    if not is_short_corner(start):
        return position
    for later in range(position + 1, len(events)):
        event = events[later]
        if event["period"] != start["period"] or seconds_since(event, start) > CROSS_WINDOW:
            return None
        if (
            event["type"]["name"] == "Pass"
            and event["team"]["name"] == start["team"]["name"]
            and event["possession"] == start["possession"]
            and event["pass"].get("cross", False)
        ):
            return later
    return None


def keeper_action(event: dict) -> str | None:
    keeper = event.get("goalkeeper", {})
    if keeper.get("outcome", {}).get("name") == "Fail":
        return None
    return keeper.get("type", {}).get("name")


def is_touch(event: dict) -> bool:
    kind = event["type"]["name"]
    if kind == "Ball Receipt*":
        return "outcome" not in event.get("ball_receipt", {})
    if kind == "Ball Recovery":
        return not event.get("ball_recovery", {}).get("recovery_failure", False)
    if kind == "Goal Keeper":
        return keeper_action(event) in KEEPER_TOUCHES
    if kind == "50/50":
        return event["50_50"]["outcome"]["name"] in WON_5050
    return kind in ALWAYS_TOUCH


def one_touch_position(events: list[dict], position: int) -> int:
    receipt = events[position]
    if receipt["type"]["name"] != "Ball Receipt*":
        return position
    for later in range(position + 1, len(events)):
        event = events[later]
        if event["type"]["name"] in OFF_BALL_KINDS:
            continue
        same_player = event.get("player", {}).get("id") == receipt["player"]["id"]
        return later if same_player and event["type"]["name"] in ONE_TOUCH_KINDS else position
    return position


def is_aerial(event: dict) -> bool:
    detail = event.get(event["type"]["name"].lower(), {})
    return bool(detail.get("aerial_won")) or detail.get("body_part", {}).get("name") == "Head"


def attack_frame(event: dict, attack: str) -> tuple[float, float] | None:
    if "location" not in event:
        return None
    x, y = event["location"][:2]
    return (x, y) if event["team"]["name"] == attack else (PITCH_LENGTH - x, PITCH_WIDTH - y)


def first_contact(events: list[dict], position: int) -> Contact | None:
    delivered = delivery_position(events, position)
    if delivered is None:
        return None
    delivery, attack = events[delivered], events[position]["team"]["name"]
    for later in range(delivered + 1, len(events)):
        event = events[later]
        if event["period"] != delivery["period"] or break_of(event) is not None:
            return None
        if is_touch(event):
            touched = one_touch_position(events, later)
            event = events[touched]
            return Contact(
                "attack" if event["team"]["name"] == attack else "defence",
                event.get("player", {}).get("name"),
                event["type"]["name"],
                is_aerial(event),
                attack_frame(event, attack),
                seconds_since(event, delivery),
                touched,
            )
    return None


def is_loose_contact(event: dict, side: str) -> bool:
    kind = event["type"]["name"]
    if kind == "Shot":
        return event["shot"]["outcome"]["name"] in STOPPED_SHOTS
    if side != "defence":
        return False
    if kind == "Goal Keeper":
        return keeper_action(event) not in KEEPER_HOLDS
    if kind == "Interception":
        return event["interception"]["outcome"]["name"] not in WON_INTERCEPTIONS
    return kind in ("Clearance", "Block", "Miscontrol", "Own Goal Against")


def gains_ball(event: dict, attack: str) -> bool:
    kind = event["type"]["name"]
    if event["team"]["name"] != attack:
        return opponent_controls(event, attack) and kind != "Miscontrol"
    if kind == "Carry":
        return True
    if not is_touch(event) or kind in ("Block", "Clearance", "Miscontrol", "Own Goal Against"):
        return False
    if kind == "Goal Keeper":
        return keeper_action(event) in KEEPER_HOLDS
    if kind == "Interception":
        return event["interception"]["outcome"]["name"] in IN_PLAY_INTERCEPTIONS
    return True


def second_ball(events: list[dict], position: int, contact: Contact | None) -> str | None:
    if contact is None or not is_loose_contact(events[contact.position], contact.side):
        return None
    start = events[position]
    attack = start["team"]["name"]
    for event in events[contact.position + 1 :]:
        if event["period"] != start["period"]:
            break
        side = "attack" if event["team"]["name"] == attack else "defence"
        if is_restart_pass(event):
            if event["pass"]["type"]["name"] in OUT_RESTARTS:
                return f"out_for_{side}"
            return "other_stoppage"
        reason = break_of(event)
        if reason is not None:
            if reason in STOPPAGE_TYPES and reason not in (BALL_DROP, "Half End"):
                continue
            return "other_stoppage"
        if gains_ball(event, attack):
            return f"{side}_control"
    return "other_stoppage"


def opponent_break(events: list[dict], position: int) -> OpponentBreak | None:
    phase = capped_phase(events, position)
    if phase.end_reason != "opponent_control" or phase.end_position is None:
        return None
    first = events[phase.end_position]
    opponent = first["team"]["name"]
    period_events = [event for event in events if event["period"] == first["period"]]
    after = [event for event in period_events if event["index"] >= first["index"]]
    broken = next((event for event in after if break_of(event) is not None), None)
    clean = [event for event in after if broken is None or event["index"] < broken["index"]]
    live = live_elapsed(period_events, first)
    shots = [
        event
        for event in clean
        if event["team"]["name"] == opponent and event["type"]["name"] == "Shot" and live[event["id"]] <= MAIN_SHOT_WINDOW
    ]
    _, xg = shots_summary(shots)
    origin = attack_frame(first, events[position]["team"]["name"])
    starts_advanced = origin is not None and PITCH_LENGTH - origin[0] >= FINAL_THIRD_X
    reached = None if starts_advanced else advance_of(clean, opponent, live, REACH_THIRD_SECONDS)[0]
    return OpponentBreak(phase.end_position, bool(shots), float(xg) if shots else 0.0, reached)
