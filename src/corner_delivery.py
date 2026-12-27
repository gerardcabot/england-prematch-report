import pandas as pd

from attacking_transition import match_labels
from build_up import PROCESSED_DIR, load_match, match_teams
from download_data import all_match_ids
from england_positions import TEAM, display_names
from possession_style import is_restart_pass
from set_piece_common import (
    CROSS_WINDOW,
    SET_PIECE_CAP,
    SHORT_CORNER_YARDS,
    Phase,
    capped_phase,
    delivery_position,
    delivery_zone,
    seconds_since,
)
from set_piece_corners import corner_row
from set_pieces import end_point

CASES_FILE = PROCESSED_DIR / "corner_cases_england.csv"
SUMMARY_FILE = PROCESSED_DIR / "corner_cases_summary.csv"
DEFINITIONS_FILE = PROCESSED_DIR / "corner_cases_definitions.csv"

SWINGS = {"Outswinging": "outswinging", "Inswinging": "inswinging"}
FEET = {"Left Foot": "left", "Right Foot": "right"}
CASE = "case"
CLUE = "clue found by looking at the data"


def is_corner(event: dict) -> bool:
    return event["type"]["name"] == "Pass" and event["pass"].get("type", {}).get("name") == "Corner"


def restart_team_after(events: list[dict], phase: Phase) -> str | None:
    if phase.end_position is None:
        return None
    period = events[phase.end_position]["period"]
    for event in events[phase.end_position :]:
        if event["period"] != period:
            return None
        if is_restart_pass(event):
            return event["team"]["name"]
    return None


def outcome_of(events: list[dict], phase: Phase, team: str, goals: int) -> str:
    if goals:
        return "goal"
    if phase.shots:
        return "shot"
    if phase.end_reason == "opponent_control":
        return "lost: opponent control"
    if phase.end_reason in ("time_cap", "back_in_own_half"):
        return "retained: no opponent control"
    restart = restart_team_after(events, phase)
    if restart is None:
        return "period end"
    return "retained: next restart won" if restart == team else "lost: opponent restart"


def possession_shots(events: list[dict], position: int) -> list[dict]:
    start = events[position]
    return [
        event
        for event in events[position + 1 :]
        if event["possession"] == start["possession"]
        and event["period"] == start["period"]
        and event["type"]["name"] == "Shot"
        and event["team"]["name"] == start["team"]["name"]
    ]


def case_row(events: list[dict], position: int, names: dict[str, str]) -> dict:
    start = events[position]
    row = corner_row(events, position, names)
    phase = capped_phase(events, position)
    delivered = delivery_position(events, position)
    crossed = row["short"] and delivered is not None
    delivery = start if delivered is None else events[delivered]
    zone = None if delivered is None else delivery_zone(delivery)
    delivery_end = end_point(delivery)
    same_possession = possession_shots(events, position)
    contact_team = None
    if row["contact_side"] is not None:
        attack, defence = row["team"], next(e["team"]["name"] for e in events if e["team"]["name"] != row["team"])
        contact_team = attack if row["contact_side"] == "attack" else defence
    return {
        "period": start["period"],
        "minute": start["minute"],
        "clock": row["clock"],
        "attacking_team": row["team"],
        "corner_side": row["pitch_side"],
        "taker": row["taker"],
        "foot": FEET.get(start["pass"].get("body_part", {}).get("name")),
        "swing": "other" if row["short"] else SWINGS.get(row["technique"], "other"),
        "statsbomb_technique": row["technique"],
        "height": row["height"],
        "delivery": "short" if row["short"] else "direct",
        "crossed_after_short": crossed,
        "crosser": names.get(delivery["player"]["name"], delivery["player"]["name"]) if crossed else None,
        "zone_post": None if zone is None else zone.post,
        "zone_depth": "short, no cross" if delivered is None else "outside box" if zone is None else zone.depth,
        "first_contact_side": row["contact_side"],
        "first_contact_team": contact_team,
        "first_contact_player": row["contact_player"],
        "first_contact_kind": row["contact_kind"],
        "with_shot": row["shots"] > 0,
        "shots": row["shots"],
        "xg": round(row["xg"], 4),
        "goals": row["goals"],
        "goal": row["goals"] > 0,
        "shooters": row["shooters"],
        "shot_outcomes": row["shot_outcomes"],
        "shot_xg": row["shot_xg"],
        "shot_seconds": row["shot_seconds"],
        "with_shot_same_possession": bool(same_possession),
        "shots_same_possession": len(same_possession),
        "shot_seconds_same_possession": "; ".join(f"{seconds_since(s, start):.1f}" for s in same_possession),
        "outcome": outcome_of(events, phase, row["team"], row["goals"]),
        "phase_end": phase.end_reason,
        "phase_seconds": phase.end_seconds,
        "attack_foul": row["attack_foul"],
        "fouler": row["fouler"],
        "corner_x": start["location"][0],
        "corner_y": start["location"][1],
        "corner_end_x": row["end_x"],
        "corner_end_y": row["end_y"],
        "plot_x": delivery_end[0],
        "plot_y": delivery_end[1],
        "plot_y_from_left": row["plot_y"],
        "first_contact_x": row["contact_x"],
        "first_contact_y": row["contact_y"],
        "index": start["index"],
        "event_id": start["id"],
    }


def build_corners() -> pd.DataFrame:
    teams, labels = match_teams(), match_labels()
    names: dict[str, str] = {}
    for team in sorted({t for pair in teams.values() for t in pair}):
        names |= display_names(team)
    rows: list[dict] = []
    for match_id in all_match_ids():
        events = load_match(match_id)
        for position, event in enumerate(events):
            if not is_corner(event):
                continue
            attack = event["team"]["name"]
            side = "for" if attack == TEAM else "against" if TEAM in teams[match_id] else "other_matches"
            opponent = next((t for t in teams[match_id] if t != TEAM), None) if side != "other_matches" else None
            rows.append(
                {
                    "match": labels.get(match_id),
                    "match_id": match_id,
                    "opponent": opponent,
                    "side": side,
                    **case_row(events, position, names),
                }
            )
    return pd.DataFrame(rows)


def england_cases(corners: pd.DataFrame) -> pd.DataFrame:
    england = corners[corners["side"] != "other_matches"].copy()
    england["side"] = pd.Categorical(england["side"], ["for", "against"])
    england = england.sort_values(["side", "match", "index"])
    england.insert(4, "case_number", england.groupby("side", observed=True).cumcount() + 1)
    return england.reset_index(drop=True)


def count_row(key: str, cell: pd.DataFrame, hits: pd.Series, nature: str, description: str) -> dict:
    return {
        "key": key,
        "count": int(hits.sum()),
        "out_of": len(cell),
        "matches": int(cell["match_id"].nunique()),
        "matches_with_count": int(cell.loc[hits, "match_id"].nunique()),
        "nature": nature,
        "description": description,
    }


def swing_rows(group: str, label: str, cell: pd.DataFrame) -> list[dict]:
    rows = []
    for swing in SWINGS.values():
        part = cell[cell["swing"] == swing]
        touched = part.dropna(subset=["first_contact_side"])
        won = touched["first_contact_side"] == "attack"
        rows += [
            count_row(f"{group}_{swing}_first_contact", touched, won, CLUE, f"{label}, {swing}: attacking team touches first, of those touched"),
            count_row(f"{group}_{swing}_with_shot_phase", part, part["with_shot"], CLUE, f"{label}, {swing}: shot inside the set-piece phase (rule of the note)"),
            count_row(f"{group}_{swing}_with_shot_same_possession", part, part["with_shot_same_possession"], CLUE, f"{label}, {swing}: any later shot in the same StatsBomb possession"),
        ]
    return rows


def side_rows(side: str, cell: pd.DataFrame) -> list[dict]:
    label = "England corners" if side == "for" else "Corners against England"
    every = pd.Series(True, index=cell.index)
    rows = [
        count_row(f"{side}_corners", cell, every, CASE, label),
        count_row(f"{side}_with_shot_phase", cell, cell["with_shot"], CASE, f"{label}: shot inside the set-piece phase (rule of the note)"),
        count_row(f"{side}_with_shot_same_possession", cell, cell["with_shot_same_possession"], CASE, f"{label}: any later shot in the same StatsBomb possession"),
        count_row(f"{side}_goals", cell, cell["goal"], CASE, f"{label}: goal inside the phase"),
        count_row(f"{side}_short", cell, cell["delivery"] == "short", CASE, f"{label}: taken short"),
        count_row(f"{side}_attack_foul", cell, cell["attack_foul"].astype(bool), CASE, f"{label}: foul by the attacking team in the phase"),
    ]
    for swing in (*SWINGS.values(), "other"):
        rows.append(count_row(f"{side}_swing_{swing}", cell, cell["swing"] == swing, CASE, f"{label}: swing {swing}"))
    touched = cell.dropna(subset=["first_contact_side"])
    rows.append(count_row(f"{side}_first_contact_attack", touched, touched["first_contact_side"] == "attack", CASE, f"{label}: attacking team touches first, of those touched"))
    for opponent in cell["opponent"].unique():
        rows.append(count_row(f"{side}_opponent_{opponent}", cell, cell["opponent"] == opponent, CASE, f"{label}: match v {opponent}"))
    for depth in ("beyond", "six_yard", "outside box", "short, no cross"):
        part = cell[cell["zone_depth"] == depth]
        contact = part.dropna(subset=["first_contact_side"])
        slug = depth.replace(", ", "_").replace(" ", "_")
        rows.append(count_row(f"{side}_depth_{slug}_with_shot", part, part["with_shot"], CASE, f"{label} landing in '{depth}': shot in the phase"))
        rows.append(count_row(f"{side}_depth_{slug}_first_contact", contact, contact["first_contact_side"] == "attack", CASE, f"{label} landing in '{depth}': attacking team touches first, of those touched"))
    for post in ("near", "central", "far"):
        part = cell[cell["zone_post"] == post]
        rows.append(count_row(f"{side}_post_{post}_with_shot", part, part["with_shot"], CASE, f"{label} to the {post} post zone: shot in the phase"))
    return rows


def build_summary(corners: pd.DataFrame, cases: pd.DataFrame) -> pd.DataFrame:
    own, rival = (cases[cases["side"] == side].reset_index(drop=True) for side in ("for", "against"))
    rows = side_rows("for", own) + side_rows("against", rival)
    rows += swing_rows("for", "England corners", own)
    half = own.index < len(own) // 2
    slices = {
        "early": (half, "first 12"),
        "late": (~half, "last 12"),
        "odd": (own.index % 2 == 0, "odd-numbered"),
        "even": (own.index % 2 == 1, "even-numbered"),
        "without_slovakia": (own["opponent"] != "Slovakia", "without Slovakia"),
    }
    for name, (mask, text) in slices.items():
        rows += swing_rows(f"for_{name}", f"England corners, {text}", own[mask])
    rows += swing_rows("against", "Corners against England", rival)
    rows += swing_rows("other_matches", "Matches without England", corners[corners["side"] == "other_matches"])
    for taker, foot in (("Foden", "left"), ("Trippier", "right")):
        for side in ("left", "right"):
            part = own[(own["taker"] == taker) & (own["foot"] == foot) & (own["corner_side"] == side)]
            for swing in SWINGS.values():
                rows.append(count_row(f"for_{taker}_{side}_{swing}", part, part["swing"] == swing, CLUE, f"{taker} ({foot} foot) from the {side}: {swing}"))
    near = rival[rival["zone_post"] == "near"]
    rows.append(count_row("against_near_post_first_contact_Bellingham", near, near["first_contact_player"] == "Bellingham", CLUE, "Corners against England to the near post zone: Bellingham touches first"))
    table = pd.DataFrame(rows)
    if table["key"].duplicated().any():
        raise ValueError("Duplicated summary keys")
    return table


def build_definitions() -> pd.DataFrame:
    rows = [
        ("scope", "All corners in England's 7 matches, periods 1 to 4 (extra time included, shoot-out has no corners). Cases, not rates: no SOLID or LEAD label.", "Our own choice of sample; src/corner_delivery.py england_cases"),
        ("side", "for: England take the corner. against: the opponent take it.", "src/corner_delivery.py"),
        ("corner_side", "Side of the pitch as seen by the attacking team.", "src/set_piece_corners.py corner_row"),
        ("foot", "Body part StatsBomb gives for the corner pass.", "StatsBomb pass.body_part"),
        ("swing", "StatsBomb pass.technique of the corner: Outswinging or Inswinging. other: Straight, or a short corner. Not derived from foot and side.", "StatsBomb pass.technique"),
        ("delivery", f"short: ground pass or shorter than {SHORT_CORNER_YARDS:g} yards. direct: the rest.", "src/set_piece_common.py is_short_corner"),
        ("crossed_after_short", f"A pass marked as cross by the same team, in the same possession, within {CROSS_WINDOW:g} s of a short corner. Zone, plot point and first contact then refer to that cross.", "src/set_piece_common.py delivery_position"),
        ("zone_post", "near, central or far, cut at the goalposts (y 36 and 44), relative to the corner side. Empty if outside the box or short with no cross.", "src/set_piece_common.py delivery_zone"),
        ("zone_depth", "six_yard: ends inside the six-yard box. beyond: rest of the penalty box. outside box, or short, no cross.", "src/set_piece_common.py delivery_zone"),
        ("first_contact", "First touch after the delivery by either team, before play stops. Empty: nobody touched it, or a short corner with no cross.", "src/set_piece_common.py first_contact"),
        ("with_shot", f"Main rule. Non-penalty shot by the attacking team before the phase ends and within {SET_PIECE_CAP:g} s of the corner. The phase ends when the opponent control the ball, play stops, the ball goes back to the attackers' own half, or a goal.", "src/set_pieces.py phase_of; src/set_piece_common.py capped_phase"),
        ("with_shot_same_possession", "Wider variant. Any later shot by the attacking team with the same StatsBomb possession number and period, with no time limit and even if the opponent touched or controlled the ball in between.", "src/corner_delivery.py possession_shots"),
        ("xg, shots, goals", "Only shots counted by with_shot. Goals include own goals in the phase.", "src/set_piece_corners.py corner_row"),
        ("outcome", "goal or shot if there is one in the phase. retained: the opponent do not control it before the cap, it goes back to the attackers' own half, or the next restart is theirs. lost: opponent control or opponent restart.", "src/corner_delivery.py outcome_of"),
        ("plot_x, plot_y", "End point of the delivery (the cross, if crossed_after_short) in StatsBomb coordinates, attacking team towards x = 120. plot_y_from_left is mirrored so every corner comes from the left.", "src/corner_delivery.py case_row"),
        ("first_contact_x, first_contact_y", "Place of the first contact in the attacking team's coordinates, not mirrored.", "src/set_piece_common.py attack_frame"),
        ("nature: case", "A plain count of cases.", "Our own label; src/corner_delivery.py count_row"),
        ("nature: clue found by looking at the data", "The comparison was chosen after looking at the data, not a prior hypothesis. To be said wherever it is shown.", "Our own label; src/corner_delivery.py count_row"),
        ("matches, matches_with_count", "Matches with at least one corner in out_of, and in count.", "src/corner_delivery.py count_row"),
    ]
    return pd.DataFrame(rows, columns=["term", "definition", "source"])


def export() -> None:
    corners = build_corners()
    cases = england_cases(corners)
    summary = build_summary(corners, cases)
    cases.to_csv(CASES_FILE, index=False)
    summary.to_csv(SUMMARY_FILE, index=False)
    build_definitions().to_csv(DEFINITIONS_FILE, index=False)
    print(summary[["key", "count", "out_of", "matches", "matches_with_count", "nature"]].to_string())


if __name__ == "__main__":
    export()
