from collections.abc import Callable

import pandas as pd

from attacking_transition import match_labels
from build_up import (
    AERIAL_WINDOW,
    FINE_POSITION_GROUPS,
    GOALKEEPER,
    HALFWAY_X,
    INJURY_CLEARANCE,
    LANE_EDGES,
    PROCESSED_DIR,
    REGULAR_PERIODS,
    first_pass_follow_up,
    is_long_wyscout,
    landing_band,
    lane_of,
    load_match,
    match_teams,
    shots_xg,
    split_possessions,
)
from defensive_transition import break_of
from download_data import all_match_ids
from england_positions import TEAM
from players_common import MIN_ATTEMPTS, MIN_MINUTES, MINUTES_FILE, pitch_intervals
from set_piece_common import (
    IN_PLAY_INTERCEPTIONS,
    KEEPER_HOLDS,
    attack_frame,
    is_aerial,
    is_touch,
    keeper_action,
    one_touch_position,
    seconds_since,
)
from set_piece_penalties import england_penalties, name_of

PASSES_FILE = PROCESSED_DIR / "goalkeeper_passes.csv"
SUMMARY_FILE = PROCESSED_DIR / "goalkeeper_summary.csv"
PEERS_FILE = PROCESSED_DIR / "goalkeeper_peers.csv"
PENALTIES_FILE = PROCESSED_DIR / "goalkeeper_penalties.csv"
SECOND_BALLS_FILE = PROCESSED_DIR / "goalkeeper_second_balls.csv"
DEFINITIONS_FILE = PROCESSED_DIR / "goalkeeper_definitions.csv"

KEEPER_NAME = "Jordan Pickford"
LANE_DEFINITION = "thirds_of_width"
OUR_SIDE = {"left": "our_right", "centre": "centre", "right": "our_left"}
FEET_IN_PLAY = "feet_in_play"
FROM_HANDS = ("Keeper Arm", "Drop Kick")
LONG_PASS_GROUPS = ("GK", "CB", "FB")
NEVER_CONTROL = frozenset({"Clearance", "Block", "Miscontrol", "Own Goal Against", "Shot"})
GOAL_KICK = "Goal Kick"
OPPONENT = "opponent"
UNRESOLVED = "unresolved"
DESCRIPTION = "description"
CASE = "case"
LATER_LEAD = "later_lead"
TOP_MATCHES = 3

Count = tuple[pd.Series, pd.Series]
Metric = tuple[str, str, Callable[[pd.DataFrame], Count]]


def pass_type_name(event: dict) -> str | None:
    return event["pass"].get("type", {}).get("name")


def keeper_pass_kind(event: dict, previous_team_pass: dict | None) -> str:
    restart = pass_type_name(event)
    if restart == GOAL_KICK:
        return "goal_kick"
    if restart == "Free Kick":
        return "free_kick"
    if event["pass"].get("body_part", {}).get("name") in FROM_HANDS:
        return "from_hands"
    after_kick_off = previous_team_pass is not None and pass_type_name(previous_team_pass) == "Kick Off"
    if event["play_pattern"]["name"] == "From Kick Off" and after_kick_off:
        return "kick_off_routine"
    return FEET_IN_PLAY


def keeper_pass_row(match_id: int, opponent: str, event: dict, chain: list[dict], next_chain: list[dict] | None, events: list[dict]) -> dict:
    team = event["team"]["name"]
    details = event["pass"]
    following = [e for e in events if e["index"] > event["index"]]
    after = first_pass_follow_up(event, chain, next_chain, following, team)
    lost = after["first_pass_follow_up"] == "lost"
    shots, xg = shots_xg(next_chain, opponent) if lost else (0, 0.0)
    end_x, end_y = details["end_location"][:2]
    target = after["first_pass_target"]
    return {
        "match_id": match_id,
        "team": team,
        "opponent": opponent,
        "player": event["player"]["name"],
        "period": event["period"],
        "clock_minute": event["minute"],
        "clock_second": event["second"],
        "pressed": bool(event.get("under_pressure", False)),
        "long": is_long_wyscout(details["length"], details["height"]["name"]),
        "height": details["height"]["name"],
        "length_yards": details["length"],
        "complete": "outcome" not in details,
        "x": event["location"][0],
        "y": event["location"][1],
        "end_x": end_x,
        "end_y": end_y,
        "lane_definition": LANE_DEFINITION,
        "end_lane_england_view": lane_of(end_y),
        "end_lane_our_view": OUR_SIDE[lane_of(end_y)],
        "end_band": after["first_pass_end_band"],
        "target": None if target is None else name_of(target, team),
        "what_next": after["first_pass_follow_up"],
        "lost": lost,
        "rival_shots_after_loss": shots,
        "rival_xg_after_loss": xg,
        "pass_id": event["id"],
    }


def match_keeper_passes(match_id: int, teams: tuple[str, str]) -> list[dict]:
    events = load_match(match_id)
    chains = split_possessions(events)
    slots = {number: slot for slot, (number, _) in enumerate(chains)}
    previous: dict[str, dict] = {}
    rows = []
    for event in events:
        if event["type"]["name"] != "Pass":
            continue
        team = event["team"]["name"]
        before = previous.get(team)
        previous[team] = event
        if event["period"] not in REGULAR_PERIODS or event["position"]["name"] != GOALKEEPER:
            continue
        if keeper_pass_kind(event, before) != FEET_IN_PLAY:
            continue
        slot = slots[event["possession"]]
        next_chain = chains[slot + 1][1] if slot + 1 < len(chains) else None
        opponent = teams[1] if team == teams[0] else teams[0]
        rows.append(keeper_pass_row(match_id, opponent, event, chains[slot][1], next_chain, events))
    return rows


def keeper_passes() -> pd.DataFrame:
    teams = match_teams()
    return pd.DataFrame([row for match_id in all_match_ids() for row in match_keeper_passes(match_id, teams[match_id])])


def without_rival_matches_against_england(passes: pd.DataFrame) -> pd.DataFrame:
    return passes[passes["team"].eq(TEAM) | passes["opponent"].ne(TEAM)]


def minutes_without_rival_matches_against_england() -> pd.DataFrame:
    teams = match_teams()
    rows = [
        {"team": interval.team, "player": interval.player, "minutes_regular": interval.minutes}
        for match_id in all_match_ids()
        for interval in pitch_intervals(match_id, load_match(match_id))
        if interval.period in REGULAR_PERIODS and (interval.team == TEAM or TEAM not in teams[match_id])
    ]
    return pd.DataFrame(rows).groupby(["team", "player"], as_index=False).sum()


def regular_keepers() -> pd.DataFrame:
    players = pd.read_csv(MINUTES_FILE)
    keepers = players.loc[players["primary_position"].eq(GOALKEEPER), ["team", "player"]]
    table = keepers.merge(minutes_without_rival_matches_against_england(), on=["team", "player"], validate="one_to_one")
    return table[table["minutes_regular"].ge(MIN_MINUTES)]


def peer_table(passes: pd.DataFrame, keepers: pd.DataFrame) -> pd.DataFrame:
    pressed, long, lost = passes["pressed"], passes["long"], passes["lost"]
    flags = passes[["team", "player"]].assign(
        pressed=pressed,
        pressed_long=pressed & long,
        pressed_complete=pressed & passes["complete"],
        pressed_short=pressed & ~long,
        pressed_short_complete=pressed & ~long & passes["complete"],
        pressed_lost=pressed & lost,
        pressed_lost_rival_shots=passes["rival_shots_after_loss"].where(pressed, 0),
        pressed_lost_rival_xg=passes["rival_xg_after_loss"].where(pressed, 0.0),
        unpressed=~pressed,
        unpressed_long=~pressed & long,
        unpressed_complete=~pressed & passes["complete"],
        unpressed_lost=~pressed & lost,
    )
    totals = flags.groupby(["team", "player"], as_index=False).sum()
    table = keepers.merge(totals, on=["team", "player"], how="left", validate="one_to_one")
    table["pct_long_pressed"] = 100 * table["pressed_long"] / table["pressed"]
    table["pct_long_unpressed"] = 100 * table["unpressed_long"] / table["unpressed"]
    table["pct_long_change"] = table["pct_long_pressed"] - table["pct_long_unpressed"]
    table["enough_passes"] = table[["pressed", "unpressed"]].min(axis=1).ge(MIN_ATTEMPTS)
    table["is_england"] = table["team"].eq(TEAM)
    table["player"] = [name_of(player, team) for player, team in zip(table["player"], table["team"])]
    return table.sort_values(["pct_long_change", "team", "player"], ascending=[False, True, True], kind="stable")


def is_control(event: dict) -> bool:
    kind = event["type"]["name"]
    if kind == "Carry":
        return True
    if not is_touch(event) or kind in NEVER_CONTROL or is_aerial(event):
        return False
    if kind == "Goal Keeper":
        return keeper_action(event) in KEEPER_HOLDS
    if kind == "Interception":
        return event["interception"]["outcome"]["name"] in IN_PLAY_INTERCEPTIONS
    if kind == "50/50":
        return event["50_50"]["outcome"]["name"] == "Won"
    return True


def next_touch(events: list[dict], position: int, control_only: bool) -> int | None:
    period = events[position]["period"]
    for later in range(position + 1, len(events)):
        event = events[later]
        if event["period"] != period or break_of(event) is not None:
            return None
        if is_touch(event) or event["type"]["name"] == "Carry":
            touched = one_touch_position(events, later)
            if not control_only or is_control(events[touched]):
                return touched
    return None


def possession_winner(events: list[dict], position: int) -> str | None:
    period = events[position]["period"]
    for later in range(position, len(events)):
        event = events[later]
        if event["period"] != period or break_of(event) is not None:
            return None
        owns = event["possession_team"]["name"] == event["team"]["name"]
        if is_control(event) and owns and one_touch_position(events, later) == later:
            return event["team"]["name"]
    return None


def is_long_from_the_back(event: dict) -> bool:
    if event["type"]["name"] != "Pass" or event["period"] not in REGULAR_PERIODS or event["location"][0] >= HALFWAY_X:
        return False
    details = event["pass"]
    if pass_type_name(event) == "Throw-in" or details.get("outcome", {}).get("name") == INJURY_CLEARANCE:
        return False
    return passer_group(event) in LONG_PASS_GROUPS and is_long_wyscout(details["length"], details["height"]["name"])


def passer_group(event: dict) -> str:
    return next(group for key, group in FINE_POSITION_GROUPS if key in event["position"]["name"])


def winner_side(winner: str | None, team: str) -> str:
    if winner is None:
        return UNRESOLVED
    return team if winner == team else OPPONENT


def long_pass_row(match_id: int, opponent: str, events: list[dict], position: int) -> dict:
    start = events[position]
    team = start["team"]["name"]
    end_x, end_y = start["pass"]["end_location"][:2]
    following = [
        e for e in events[position + 1 :] if e["period"] == start["period"] and seconds_since(e, start) <= AERIAL_WINDOW
    ]
    target = first_pass_follow_up(start, [], None, following, team)["first_pass_target"]
    row = {
        "match_id": match_id,
        "team": team,
        "opponent": opponent,
        "period": start["period"],
        "clock_minute": start["minute"],
        "clock_second": start["second"],
        "passer": name_of(start["player"]["name"], team),
        "passer_group": passer_group(start),
        "pass_type": pass_type_name(start) or "Open play",
        "target": None if target is None else name_of(target, team),
        "pass_end_x": end_x,
        "pass_end_y": end_y,
        "pass_id": start["id"],
        "has_contact": False,
        "loose_contact": False,
        "has_second_ball": False,
    }
    touched = next_touch(events, position, False)
    if touched is None:
        return row
    contact = events[touched]
    contact_x, contact_y = attack_frame(contact, team)
    row |= {
        "has_contact": True,
        "loose_contact": not is_control(contact),
        "contact_x": contact_x,
        "contact_y": contact_y,
        "contact_team": winner_side(contact["team"]["name"], team),
    }
    controlled = next_touch(events, touched, True) if row["loose_contact"] else None
    if controlled is None:
        return row
    second = events[controlled]
    second_x, second_y = attack_frame(second, team)
    return row | {
        "has_second_ball": True,
        "second_x": second_x,
        "second_y": second_y,
        "lane_definition": LANE_DEFINITION,
        "second_lane_england_view": lane_of(second_y),
        "second_lane_our_view": OUR_SIDE[lane_of(second_y)],
        "second_band": landing_band(second_x),
        "second_seconds_after_contact": seconds_since(second, contact),
        "won_by_first_control": winner_side(second["team"]["name"], team),
        "won_by_statsbomb_possession": winner_side(possession_winner(events, touched), team),
        "first_control_player": name_of(second["player"]["name"], second["team"]["name"]),
        "second_ball_id": second["id"],
    }


def long_passes() -> pd.DataFrame:
    teams = match_teams()
    rows = []
    for match_id in all_match_ids():
        events = load_match(match_id)
        for position, event in enumerate(events):
            if is_long_from_the_back(event):
                home, away = teams[match_id]
                opponent = away if event["team"]["name"] == home else home
                rows.append(long_pass_row(match_id, opponent, events, position))
    return pd.DataFrame(rows)


def second_ball_table(passes: pd.DataFrame) -> pd.DataFrame:
    table = passes[passes["has_second_ball"]].drop(columns=["has_contact", "loose_contact", "has_second_ball"])
    goal_kick = table["pass_type"].eq(GOAL_KICK)
    return table.assign(is_goal_kick=goal_kick, goal_kick_cut_claim=goal_kick.map({True: LATER_LEAD, False: None}))


def keeper_metrics() -> list[Metric]:
    return [
        ("pressed_of_feet_in_play", DESCRIPTION, lambda d: (d["pressed"], d["pressed"] | True)),
        ("long_when_pressed", DESCRIPTION, lambda d: (d["long"], d["pressed"])),
        ("long_when_not_pressed", DESCRIPTION, lambda d: (d["long"], ~d["pressed"])),
        ("complete_when_pressed", DESCRIPTION, lambda d: (d["complete"], d["pressed"])),
        ("complete_when_not_pressed", DESCRIPTION, lambda d: (d["complete"], ~d["pressed"])),
        ("complete_short_when_pressed", DESCRIPTION, lambda d: (d["complete"], d["pressed"] & ~d["long"])),
        ("lost_when_pressed", CASE, lambda d: (d["lost"], d["pressed"])),
        ("lost_when_not_pressed", CASE, lambda d: (d["lost"], ~d["pressed"])),
    ]


def second_ball_metrics() -> list[Metric]:
    second = "second_lane_our_view"
    return [
        ("second_ball_centre", DESCRIPTION, lambda d: (d[second].eq("centre"), d["has_second_ball"])),
        ("second_ball_our_left", DESCRIPTION, lambda d: (d[second].eq("our_left"), d["has_second_ball"])),
        ("second_ball_our_right", DESCRIPTION, lambda d: (d[second].eq("our_right"), d["has_second_ball"])),
        ("second_ball_won_first_control", DESCRIPTION, lambda d: (d["won_by_first_control"].eq(d["team"]), d["has_second_ball"])),
        (
            "second_ball_won_statsbomb_possession",
            DESCRIPTION,
            lambda d: (
                d["won_by_statsbomb_possession"].eq(d["team"]),
                d["has_second_ball"] & d["won_by_statsbomb_possession"].ne(UNRESOLVED),
            ),
        ),
        ("goal_kick_second_ball_our_left", LATER_LEAD, lambda d: (d[second].eq("our_left"), d["has_second_ball"] & d["pass_type"].eq(GOAL_KICK))),
    ]


def summary_row(topic: str, metric: str, claim: str, count: int, n: int | None, **extra: object) -> dict:
    return {"topic": topic, "metric": metric, "claim_type": claim, "count": count, "n": n, "pct": 100 * count / n if n else None} | extra


def compared_rows(topic: str, data: pd.DataFrame, group: str, minimum: int, metrics: list[Metric]) -> list[dict]:
    rows = []
    england = data["team"].eq(TEAM)
    for metric, claim, select in metrics:
        hit, base = select(data)
        hit = hit & base
        cells = pd.DataFrame({"hit": hit, "base": base, "group": data[group]})[~england].groupby("group").sum()
        cells = cells[cells["base"] >= minimum]
        shares = 100 * cells["hit"] / cells["base"]
        count, n = int(hit[england].sum()), int(base[england].sum())
        rows.append(
            summary_row(
                topic,
                metric,
                claim,
                count,
                n,
                peer_mean_pct=shares.mean(),
                peer_median_pct=shares.median(),
                peers=len(shares),
                rank_high_to_low=int((shares > 100 * count / n).sum()) + 1,
            )
        )
    return rows


def summary_table(passes: pd.DataFrame, balls: pd.DataFrame, penalties: pd.DataFrame, keepers: pd.DataFrame) -> pd.DataFrame:
    regulars = passes[passes["player"].isin(keepers["player"])]
    pressed = passes[passes["team"].eq(TEAM) & passes["pressed"]]
    lost = pressed[pressed["lost"]]
    by_match = pressed["match_id"].value_counts()
    england = balls[balls["team"].eq(TEAM)]
    goal_kicks = england[england["has_second_ball"] & england["pass_type"].eq(GOAL_KICK)]
    ours, faced = penalties[penalties["team"].eq(TEAM)], penalties[penalties["goalkeeper"].eq(name_of(KEEPER_NAME, TEAM))]
    rows = compared_rows("pickford", regulars, "player", MIN_ATTEMPTS, keeper_metrics())
    rows += [
        summary_row("pickford", "rival_shots_after_pressed_losses", CASE, int(lost["rival_shots_after_loss"].sum()), None, xg=lost["rival_xg_after_loss"].sum()),
        summary_row("pickford", "pressed_in_top_3_matches", DESCRIPTION, int(by_match.head(TOP_MATCHES).sum()), len(pressed)),
        summary_row("penalties", "england_scored", CASE, int(ours["outcome"].eq("Goal").sum()), len(ours)),
        summary_row("penalties", "pickford_saved", CASE, int(faced["outcome"].eq("Saved").sum()), len(faced)),
        summary_row("second_ball", "long_passes_goalkeeper", DESCRIPTION, int(england["passer_group"].eq("GK").sum()), len(england)),
        summary_row("second_ball", "loose_first_contacts", DESCRIPTION, int(england["loose_contact"].sum()), int(england["has_contact"].sum())),
    ]
    rows += compared_rows("second_ball", balls, "team", 1, second_ball_metrics())
    rows.append(
        summary_row("second_ball", "goal_kick_second_ball_won_first_control", LATER_LEAD, int(goal_kicks["won_by_first_control"].eq(TEAM).sum()), len(goal_kicks))
    )
    table = pd.DataFrame(rows)
    table["lane_definition"] = table["metric"].str.contains("our_|centre").map({True: LANE_DEFINITION, False: None})
    return table


def penalty_table() -> pd.DataFrame:
    table = england_penalties()
    shootout = table["context"].eq("shootout")
    table["opponent"] = [next(t for t in match.split(" v ") if t != TEAM) for match in table["match"]]
    table["moment"] = [
        f"shoot-out, kick {order}" if is_shootout else f"minute {minute + 1}"
        for is_shootout, order, minute in zip(shootout, table["team_order"], table["minute"])
    ]
    table["claim_type"] = CASE
    columns = ["match_id", "opponent", "team", "context", "moment", "minute", "shootout_order", "team_order", "taker", "foot"]
    columns += ["side_taker_view", "height_band", "end_y", "end_z", "outcome", "goalkeeper", "goalkeeper_body_part", "claim_type"]
    return table[columns].rename(columns={"minute": "clock_minute"})


def definitions_table() -> pd.DataFrame:
    low, high = LANE_EDGES
    rows = [
        ("feet_in_play", "Goalkeeper pass that is not a goal kick, a free kick, from the hands (Keeper Arm, Drop Kick) or the pass back from the team's own kick-off. Regular time only", "own, from StatsBomb fields"),
        ("pressed", "StatsBomb under_pressure flag on the pass", "StatsBomb"),
        ("long", "High Pass over 25 m, or Ground/Low Pass over 45 m", "Wyscout"),
        ("complete", "Pass without a pass outcome", "StatsBomb"),
        ("what_next", "complete; retained: incomplete but the team has it again in the same possession; restart_team: the team has the next possession; lost: the opponent has the next possession", "own, src/build_up.py"),
        ("rival_xg_after_loss", "Opponent shots and xG in the possession right after a lost pass", "own, StatsBomb xG"),
        ("lane_definition", f"{LANE_DEFINITION}: equal thirds of the pitch width, cuts at y = {low:.1f} and {high:.1f}. Not the 18/30/50/62 lanes nor the 30/50 split of other pages", "own, src/build_up.py"),
        ("our_view", "England's right is our left. Coordinates keep England's attacking direction", "own"),
        ("peers", f"Goalkeepers of the other teams, without their match against England, with {MIN_MINUTES}+ regular minutes in the rest; a percentage needs {MIN_ATTEMPTS}+ attempts in the rest. England is left out of mean and median. The second_ball rows compare teams and keep every match", "own, src/players_common.py"),
        ("long_pass_from_the_back", "Long pass from the own half by a goalkeeper, centre back, full back or wing back. No throw-ins, no balls kicked out for an injury. Goal kicks and free kicks count", "own"),
        ("second_ball", "First controlled action by either team after a loose first contact (header, clearance, block, miscontrol), before any stoppage", "own"),
        ("won_by_first_control", "Team of that first controlled action", "own"),
        ("won_by_statsbomb_possession", "Team that controls the ball while StatsBomb gives it the possession; unresolved if play stops first", "own, StatsBomb possession"),
        ("side_taker_view", "Thirds of the goal width, seen by the taker. The side the goalkeeper dives to is not in the data", "own, src/set_piece_penalties.py"),
        ("claim_type", f"{DESCRIPTION}: a count of what happened; {CASE}: too few to be a rate, list them; {LATER_LEAD}: cut found after seeing the data, check on video", "own"),
    ]
    return pd.DataFrame(rows, columns=["name", "definition", "source"])


def england_rows(table: pd.DataFrame) -> pd.DataFrame:
    chosen = table[table["team"].eq(TEAM)].copy()
    chosen.insert(1, "match", chosen["match_id"].map(match_labels()))
    return chosen


def main() -> None:
    passes = keeper_passes()
    balls = long_passes()
    penalties = penalty_table()
    keepers = regular_keepers()
    compared_passes = without_rival_matches_against_england(passes)
    pickford = england_rows(passes)
    pickford["player"] = [name_of(player, TEAM) for player in pickford["player"]]
    outputs = {
        PASSES_FILE: pickford,
        SUMMARY_FILE: summary_table(compared_passes, balls, penalties, keepers),
        PEERS_FILE: peer_table(compared_passes, keepers),
        PENALTIES_FILE: penalties,
        SECOND_BALLS_FILE: second_ball_table(england_rows(balls)),
        DEFINITIONS_FILE: definitions_table(),
    }
    for path, table in outputs.items():
        table.to_csv(path, index=False)
        print(path.name, table.shape)
    print(outputs[SUMMARY_FILE].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
