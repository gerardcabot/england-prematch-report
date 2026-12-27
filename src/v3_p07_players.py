from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from build_up import LANE_EDGES, OPTA_LONG_PASS_METRES, PROCESSED_DIR, is_long_opta, lane_of
from central_circulation_360 import BETWEEN_MAIN_MIN, NEIGHBOUR_RADIUS, RECEIPT_X_RANGE
from england_positions import TEAM, display_names
from players_common import (
    REGULAR_PERIODS,
    Match,
    interval_table,
    is_england_match,
    load_matches,
    per_match_ratio,
    player_minutes,
    pooled_shares,
    without_england_opponents,
)
from players_connections import is_progressive_pass, receipt_index
from players_pressure_target import annotate, is_open_pass, outcome_of
from possession_style import FORWARD_ANGLE

PREFIX = "v3_p07"
ELEVEN = 11
MINUTES_QUANTILE = 0.25
MINUTES_DECIMALS = 6
KEYS = ["team", "player"]
FEET = ("Left Foot", "Right Foot")
GOALKEEPER, CENTRE_BACK, FULL_BACK = "goalkeeper", "centre_back", "full_back"
MIDFIELDER, ATTACKING_MID, WIDE, STRIKER = "midfielder", "attacking_mid", "wide", "striker"


def fine_group(position: str) -> str:
    if position == "Goalkeeper":
        return GOALKEEPER
    if "Center Back" in position:
        return CENTRE_BACK
    if "Back" in position:
        return FULL_BACK
    if position == "Center Attacking Midfield":
        return ATTACKING_MID
    if position in ("Left Midfield", "Right Midfield") or "Wing" in position or "Attacking" in position:
        return WIDE
    if "Midfield" in position:
        return MIDFIELDER
    return STRIKER


def is_receipt(event: dict) -> bool:
    return (
        event["type"]["name"] == "Ball Receipt*"
        and "outcome" not in event.get("ball_receipt", {})
        and event["open_play_receipt"]
    )


def is_central_receipt(event: dict) -> bool:
    return is_receipt(event) and lane_of(event["location"][1]) == "centre"


def is_full_back_receipt(event: dict) -> bool:
    return is_receipt(event) and fine_group(event["position"]["name"]) == FULL_BACK


def is_central_full_back_receipt(event: dict) -> bool:
    return is_full_back_receipt(event) and is_central_receipt(event)


def is_long_pass(event: dict) -> bool:
    return is_open_pass(event) and is_long_opta(event["pass"]["length"])


def is_forward_pass(event: dict) -> bool:
    return is_open_pass(event) and abs(event["pass"]["angle"]) <= FORWARD_ANGLE


@dataclass(frozen=True)
class Fact:
    metric: str
    player: str
    numerator: Callable[[dict], bool]
    denominator: Callable[[dict], bool]


FACTS = (
    Fact("passes_long", "Kane", is_long_pass, is_open_pass),
    Fact("receipts_centre_full_back", "Walker", is_central_full_back_receipt, is_full_back_receipt),
    Fact("passes_progressive", "Foden", is_progressive_pass, is_open_pass),
    Fact("passes_forward", "Stones", is_forward_pass, is_open_pass),
)

DEFINITIONS = {
    "scope": "Euro 2024, 51 matches, periods 1 and 2 (normal time). England: 7 matches. Rival and score not controlled.",
    "eleven": f"The {ELEVEN} England players with most minutes in normal time.",
    "receipts, mean_x, mean_y": "Completed ball receipts, without the ones that follow a restart pass, and their mean location.",
    "pairs": "Completed passes from one player to another, without restart passes. Counts, not adjusted for the minutes played together.",
    "foot": "Foot used in most of the open-play passes played with a foot.",
    "between_lines": f"Receipt with {RECEIPT_X_RANGE[0]:.0f} <= x < {RECEIPT_X_RANGE[1]:.0f} whose 360 frame shows {BETWEEN_MAIN_MIN} or more opponents "
    f"ahead and {BETWEEN_MAIN_MIN} or more behind within {NEIGHBOUR_RADIUS:.0f} yards. "
    "frames: receipts of that zone with a usable frame. Rule of central_circulation_360.",
    "passes_long": f"Open-play passes of {OPTA_LONG_PASS_METRES:.0f} metres or more, completed or not, out of all his open-play passes.",
    "receipts_centre_full_back": f"Only receipts made while playing at full-back or wing-back, either side, for him and for his peers. Receipts in the central third of the pitch width ({LANE_EDGES[0]:.1f} <= y <= {LANE_EDGES[1]:.1f}). It is narrower than the centre lane of page 5. Out of all receipts at full-back.",
    "passes_progressive": "Completed progressive passes (Wyscout distances) out of all his open-play passes.",
    "passes_forward": "Open-play passes within 45 degrees of straight ahead, out of all his open-play passes.",
    "peers": "Players of the other 23 teams whose position group with most minutes is the same, with the minimum minutes. "
    "Their match against England is left out of their values, minutes, starts and position group.",
    "min_minutes": "First quartile of the normal-time minutes of the players of the other 23 teams with at least one start, without their match against England.",
    "rank": "1 is the highest value of the peers and the England player.",
    "same_side": "Matches in which the player is on the same side of the peer median as in all his matches together.",
}


def load_comparison_matches() -> list[Match]:
    matches = [without_england_opponents(match) for match in load_matches()]
    for match in matches:
        annotate(match)
    return matches


def minimum_minutes(players: pd.DataFrame) -> float:
    return float(players[(players["team"] != TEAM) & (players["starts"] > 0)]["minutes_regular"].quantile(MINUTES_QUANTILE))


def order_by_minutes(table: pd.DataFrame, keys: list[str], ascending: bool = True) -> pd.DataFrame:
    rounded = table.assign(rounded_minutes=table["minutes"].round(MINUTES_DECIMALS))
    directions = [ascending, *[True] * len(keys)]
    return rounded.sort_values(["rounded_minutes", *keys], ascending=directions, kind="stable").drop(columns="rounded_minutes")


def main_groups(matches: list[Match]) -> pd.Series:
    intervals = interval_table(matches)
    intervals = intervals[intervals["period"].isin(REGULAR_PERIODS)]
    minutes = intervals.assign(fine=intervals["position"].map(fine_group)).groupby([*KEYS, "fine"])["minutes"].sum()
    ordered = order_by_minutes(minutes.reset_index(), [*KEYS, "fine"])
    return ordered.drop_duplicates(KEYS, keep="last").set_index(KEYS)["fine"]


def england_events(matches: list[Match]) -> pd.DataFrame:
    names = display_names()
    own = [match for match in matches if is_england_match(match)]
    between = receipt_index(own)
    rows = []
    for match in own:
        for event in match.events:
            if event["team"]["name"] != TEAM or event["period"] not in REGULAR_PERIODS:
                continue
            passing = is_open_pass(event)
            if not passing and not is_receipt(event):
                continue
            details = event.get("pass", {})
            end = details.get("end_location", [np.nan, np.nan])
            zone = between.get(event["id"])
            rows.append(
                {
                    "match_id": match.match_id,
                    "player": names[event["player"]["name"]],
                    "position": event["position"]["name"],
                    "kind": "pass" if passing else "receipt",
                    "x": event["location"][0],
                    "y": event["location"][1],
                    "end_x": end[0],
                    "end_y": end[1],
                    "angle": details.get("angle"),
                    "completed": passing and outcome_of(event) is None,
                    "recipient": names[details["recipient"]["name"]] if "recipient" in details else None,
                    "body_part": details.get("body_part", {}).get("name"),
                    "frame": bool(not passing and zone and zone.usable),
                    "between_lines": bool(not passing and zone and zone.between),
                    **{fact.metric: fact.numerator(event) for fact in FACTS},
                }
            )
    return pd.DataFrame(rows)


def node_table(events: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    names = display_names()
    squad = players[players["team"] == TEAM].assign(player=lambda t: t["player"].map(names))
    minutes = squad.set_index("player")["minutes_regular"].sort_values(ascending=False)
    receipts = events[events["kind"] == "receipt"].groupby("player")
    nodes = receipts.agg(
        receipts=("x", "size"), mean_x=("x", "mean"), mean_y=("y", "mean"), frames=("frame", "sum"), between_lines=("between_lines", "sum")
    )
    footed = events[events["body_part"].isin(FEET)].groupby(["player", "body_part"]).size().unstack(fill_value=0)
    nodes = nodes.join(footed.rename(columns={"Left Foot": "left_foot", "Right Foot": "right_foot"}))
    nodes["foot"] = np.where(nodes["left_foot"] > nodes["right_foot"], "left", "right")
    nodes.insert(0, "minutes", minutes)
    nodes = order_by_minutes(nodes.reset_index(), ["player"], ascending=False).reset_index(drop=True)
    return nodes.assign(eleven=nodes.index < ELEVEN)


def pair_table(events: pd.DataFrame) -> pd.DataFrame:
    done = events[events["completed"]]
    pairs = done.groupby(["player", "recipient"]).agg(passes=("x", "size"), matches=("match_id", "nunique"))
    pairs = pairs.reset_index().rename(columns={"player": "passer"})
    pairs["passer_total"] = pairs.groupby("passer")["passes"].transform("sum")
    pairs["order"] = pairs.groupby("passer")["passes"].rank(method="min", ascending=False).astype(int)
    return pairs.sort_values(["passer", "order", "recipient"], kind="stable")


def peer_table(matches: list[Match], players: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    names, groups, least = display_names(), main_groups(matches), minimum_minutes(players)
    full_names = {short: full for full, short in names.items()}
    peers, summary = [], []
    for fact in FACTS:
        per_match = per_match_ratio(matches, fact.numerator, fact.denominator, True)
        values = pooled_shares(per_match).merge(players[[*KEYS, "minutes_regular"]], on=KEYS)
        values["group"] = pd.MultiIndex.from_frame(values[KEYS]).map(groups)
        own = values[(values["team"] == TEAM) & (values["player"] == full_names[fact.player])].iloc[0]
        rest = values[
            (values["team"] != TEAM) & (values["group"] == own["group"]) & (values["minutes_regular"] >= least) & values["value"].notna()
        ]
        median = rest["value"].median()
        games = per_match[(per_match["team"] == TEAM) & (per_match["player"] == own["player"]) & (per_match["denominator"] > 0)]
        same = np.sign(games["numerator"] / games["denominator"] - median) == np.sign(own["value"] - median)
        peers.append(pd.concat([rest, own.to_frame().T]).assign(metric=fact.metric))
        summary.append(
            {
                "metric": fact.metric, "player": fact.player, "group": own["group"], "numerator": int(own["numerator"]),
                "denominator": int(own["denominator"]), "value": own["value"], "peer_median": median,
                "rank": int((rest["value"] > own["value"]).sum()) + 1, "of": len(rest) + 1, "same_side": int(same.sum()),
                "matches": len(games), "min_minutes": least,
            }
        )
    columns = ["metric", "group", *KEYS, "minutes_regular", "numerator", "denominator", "value"]
    return pd.concat(peers, ignore_index=True)[columns], pd.DataFrame(summary)


def main() -> None:
    matches = load_comparison_matches()
    players = player_minutes(matches)
    events = england_events(matches)
    nodes = node_table(events, players)
    peers, summary = peer_table(matches, players)
    definitions = pd.DataFrame(DEFINITIONS.items(), columns=["item", "definition"])
    tables = {"events": events, "nodes": nodes, "pairs": pair_table(events), "peers": peers, "summary": summary, "definitions": definitions}
    for name, table in tables.items():
        table.to_csv(PROCESSED_DIR / f"{PREFIX}_{name}.csv", index=False)
    print(summary.round(3).to_string(index=False))
    print(nodes.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
