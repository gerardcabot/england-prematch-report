import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from build_up import PROCESSED_DIR, match_teams
from download_data import RAW_DIR, all_match_ids
from england_positions import TEAM, display_names

PENALTIES_FILE = PROCESSED_DIR / "set_piece_penalties.csv"
CHART_FILE = PROCESSED_DIR.parent.parent / "output" / "checks" / "set_piece_penalties.png"

SHOOTOUT_PERIOD = 5
POSTS = (36.0, 44.0)
CROSSBAR = 2.67
SIDE_CUTS = (POSTS[0] + (POSTS[1] - POSTS[0]) / 3, POSTS[1] - (POSTS[1] - POSTS[0]) / 3)
HEIGHT_CUTS = (CROSSBAR / 3, 2 * CROSSBAR / 3)
PANELS = (TEAM, "Switzerland")
MARKERS = {"Goal": ("o", "#1a7f37", "Goal"), "Saved": ("X", "#c0392b", "Saved")}
LABEL_POSITIONS = {
    "Kane": (36.5, 1.75),
    "Palmer": (38.3, 1.45),
    "Toney": (38.4, 0.55),
    "Alexander-Arnold": (37.6, 2.2),
    "Saka": (43.3, 1.0),
    "Bellingham": (42.1, 0.65),
    "Akanji": (41.2, 0.75),
    "Schär": (42.3, 1.25),
    "Shaqiri": (43.2, 1.7),
    "Amdouni": (39.7, 0.75),
}


def raw_events(match_id: int) -> list[dict]:
    events = json.loads((RAW_DIR / "events" / f"{match_id}.json").read_text(encoding="utf-8"))
    return sorted(events, key=lambda e: e["index"])


def is_penalty(event: dict) -> bool:
    return event["type"]["name"] == "Shot" and event["shot"]["type"]["name"] == "Penalty"


def name_of(player: str, team: str) -> str:
    return display_names(team).get(player, player)


def side_of(y: float) -> str:
    if y < SIDE_CUTS[0]:
        return "left"
    return "right" if y > SIDE_CUTS[1] else "centre"


def height_of(z: float) -> str:
    if z < HEIGHT_CUTS[0]:
        return "low"
    return "high" if z > HEIGHT_CUTS[1] else "middle"


def foul_player(events: list[dict], kind: str, key: str) -> str | None:
    for event in events:
        if event["type"]["name"] == kind and event.get(key, {}).get("penalty"):
            return name_of(event["player"]["name"], event["team"]["name"])
    return None


def penalty_row(match_id: int, events: list[dict], shot: dict, teams: tuple[str, str]) -> dict:
    by_id = {e["id"]: e for e in events}
    team = shot["team"]["name"]
    opponent = teams[1] if team == teams[0] else teams[0]
    keeper = next(by_id[i] for i in shot["related_events"] if by_id[i]["type"]["name"] == "Goal Keeper")
    end = shot["shot"]["end_location"]
    z = end[2] if len(end) > 2 else None
    shootout = shot["period"] == SHOOTOUT_PERIOD
    return {
        "match_id": match_id,
        "match": f"{teams[0]} v {teams[1]}",
        "team": team,
        "context": "shootout" if shootout else "in_play",
        "period": shot["period"],
        "minute": shot["minute"],
        "second": shot["second"],
        "taker": name_of(shot["player"]["name"], team),
        "foot": shot["shot"]["body_part"]["name"],
        "end_x": end[0],
        "end_y": end[1],
        "end_z": z,
        "side_taker_view": side_of(end[1]),
        "height_band": None if z is None else height_of(z),
        "outcome": shot["shot"]["outcome"]["name"],
        "xg": shot["shot"]["statsbomb_xg"],
        "goalkeeper": name_of(keeper["player"]["name"], opponent),
        "goalkeeper_event": keeper["goalkeeper"]["type"]["name"],
        "goalkeeper_technique": keeper["goalkeeper"].get("technique", {}).get("name"),
        "goalkeeper_body_part": keeper["goalkeeper"].get("body_part", {}).get("name"),
        "goalkeeper_dive_side": None,
        "won_by": None if shootout else foul_player(events, "Foul Won", "foul_won"),
        "conceded_by": None if shootout else foul_player(events, "Foul Committed", "foul_committed"),
    }


def england_penalties() -> pd.DataFrame:
    matches = match_teams()
    rows = []
    for match_id in all_match_ids():
        teams = matches[match_id]
        if TEAM not in teams:
            continue
        events = raw_events(match_id)
        rows += [penalty_row(match_id, events, e, teams) for e in events if is_penalty(e)]
    frame = pd.DataFrame(rows)
    shootout = frame["context"].eq("shootout")
    frame.loc[shootout, "shootout_order"] = frame[shootout].groupby("match_id").cumcount() + 1
    frame.loc[shootout, "team_order"] = frame[shootout].groupby(["match_id", "team"]).cumcount() + 1
    return frame.astype({"shootout_order": "Int64", "team_order": "Int64"})


def tournament_totals() -> pd.DataFrame:
    rows = []
    for match_id in all_match_ids():
        for event in raw_events(match_id):
            if is_penalty(event):
                rows.append(
                    {
                        "context": "shootout" if event["period"] == SHOOTOUT_PERIOD else "in_play",
                        "scored": event["shot"]["outcome"]["name"] == "Goal",
                        "xg": event["shot"]["statsbomb_xg"],
                    }
                )
    return pd.DataFrame(rows).groupby("context").agg(
        taken=("scored", "size"), scored=("scored", "sum"), xg_min=("xg", "min"), xg_max=("xg", "max")
    )


def left_right_check() -> pd.Series:
    ys: dict[str, list[float]] = {"Left Back": [], "Right Back": []}
    for match_id in all_match_ids():
        for event in raw_events(match_id):
            position = event.get("position", {}).get("name")
            if position in ys and "location" in event:
                ys[position].append(event["location"][1])
    return pd.Series({position: sum(values) / len(values) for position, values in ys.items()})


def draw_goal(ax: plt.Axes, team: str, kicks: pd.DataFrame) -> None:
    ax.plot([POSTS[0], POSTS[0], POSTS[1], POSTS[1]], [0, CROSSBAR, CROSSBAR, 0], color="black", linewidth=3)
    ax.axhline(0, color="black", linewidth=1)
    for y in SIDE_CUTS:
        ax.plot([y, y], [0, CROSSBAR], color="0.75", linestyle=":", linewidth=1)
    for z in HEIGHT_CUTS:
        ax.plot(POSTS, [z, z], color="0.75", linestyle=":", linewidth=1)
    for outcome, (marker, colour, label) in MARKERS.items():
        chosen = kicks[kicks["outcome"].eq(outcome)]
        ax.scatter(chosen["end_y"], chosen["end_z"], marker=marker, color=colour, s=110, label=label, zorder=3)
    for kick in kicks.itertuples():
        tag = "in play" if kick.context == "in_play" else f"#{kick.shootout_order}"
        ax.annotate(
            f"{kick.taker} ({tag})",
            xy=(kick.end_y, kick.end_z),
            xytext=LABEL_POSITIONS.get(kick.taker, (kick.end_y, kick.end_z + 0.4)),
            ha="center",
            va="center",
            fontsize=9,
            arrowprops={"arrowstyle": "-", "color": "0.5", "linewidth": 0.8, "shrinkA": 2, "shrinkB": 6},
            zorder=4,
        )
    scored = int(kicks["outcome"].eq("Goal").sum())
    ax.set_title(f"{team}: {scored} of {len(kicks)} scored", fontsize=11)
    ax.set_xlim(POSTS[0] - 0.4, POSTS[1] + 0.4)
    ax.set_ylim(-0.15, CROSSBAR + 0.15)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_chart(penalties: pd.DataFrame) -> None:
    figure, axes = plt.subplots(len(PANELS), 1, figsize=(10, 8.4))
    for ax, team in zip(axes, PANELS):
        draw_goal(ax, team, penalties[penalties["team"].eq(team)])
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    figure.suptitle("Penalties in England matches, Euro 2024 (taker's view)", fontsize=13)
    figure.text(
        0.5,
        0.05,
        "Dotted lines: thirds of goal width and height (our split). # = kick number in the shootout v Switzerland.",
        ha="center",
        fontsize=8,
        color="0.4",
    )
    figure.tight_layout(rect=(0, 0.07, 1, 0.96))
    CHART_FILE.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(CHART_FILE, dpi=150)
    plt.close(figure)


def main() -> None:
    penalties = england_penalties()
    penalties.to_csv(PENALTIES_FILE, index=False)
    draw_chart(penalties)
    print(penalties.drop(columns=["match_id", "match", "second"]).to_string(index=False))
    print(tournament_totals().to_string())
    print(left_right_check().round(1).to_string())


if __name__ == "__main__":
    main()
