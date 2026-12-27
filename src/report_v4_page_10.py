import pandas as pd
from matplotlib.figure import Figure

from england_positions import TEAM
from report_data import LEAD, england_rank, label_of, read, single
from report_v4_parts_c import (
    RIVAL,
    DotKey,
    TopFigure,
    arrow_note,
    checked_scope,
    dot_legend,
    figure_row,
    fitted_heading,
    part_pitch,
    ranked,
    rival_to_england_view,
)
from report_v4_style import (
    BODY_SIZE,
    COLUMN_STEPS,
    ENGLAND,
    LINE,
    OTHERS,
    PAGE_LEFT,
    PAGE_RIGHT,
    SECONDARY,
    SEMIBOLD,
    SMALL,
    WHITE,
    check_fits,
    create_page,
    publish,
)

PREFIX = "v3_p10"
FREE_KICKS = "attacking_free_kicks_per_100"
FOR, AGAINST = "for", "against"
TOUCH_COLOURS = {"england": ENGLAND, "rival": RIVAL}
PITCH_BOTTOM, PITCH_HEIGHT, PITCH_WIDTH_SHARE = 0.145, 0.43, 0.19
BLOCK_WIDTH, SIDE_GAP, LINE_STEP = 0.325, 0.014, 0.027
CORNER_LEFT = {FOR: PAGE_LEFT, AGAINST: PAGE_LEFT + 1.5 * COLUMN_STEPS[4]}
CORNER_X = {FOR: (94, 120.6), AGAINST: (-0.6, 26)}
CORNER_Y = (17, 63)
TITLES = {FOR: ("For", "rivals", "rival"), AGAINST: ("Against", "England", "england")}
RIGHT_COLUMN = PAGE_LEFT + 3 * COLUMN_STEPS[4]
TOP_PLAYERS = 3


def figures(summary: pd.DataFrame, teams: pd.DataFrame, counts: pd.DataFrame, penalties: pd.DataFrame) -> tuple[TopFigure, ...]:
    row = single(summary, zone="all")
    values = teams[teams["zone"] == "all"].set_index("team")["per_100"]
    if england_rank(values) != row["rank"] or abs(values.drop(TEAM).median() - row["median"]) > 1e-9:
        raise ValueError("The team table and the summary disagree")
    own, faced = penalties[penalties["team"] == TEAM], penalties[penalties["goalkeeper"] == "Pickford"]
    corners = {
        side: TopFigure(str(counts.loc[side, "corners"]), "corners", f"{counts.loc[side, 'with_shot']} with a shot, {counts.loc[side, 'goals']} goals", side.capitalize())
        for side in (FOR, AGAINST)
    }
    return (
        ranked(
            int(row["rank"]), int(row["teams"]), f"{row['per_100']:.0f}", "attacking free kicks won", f"{row['median']:.0f}", label_of(FREE_KICKS) == LEAD,
            unit="per 100 possessions",
        ),
        corners[FOR],
        corners[AGAINST],
        TopFigure(
            f"{(own['outcome'] == 'Goal').sum()} of {len(own)}", f"scored, {(own['context'] == 'shootout').sum()} in the shoot-out",
            f"Pickford saved {(faced['outcome'] == 'Saved').sum()} of {len(faced)}", "Penalties",
        ),
    )


def name_list(players: pd.DataFrame) -> list[str]:
    totals = players.groupby("player")["corners"].sum().sort_values(ascending=False, kind="stable")
    return [f"{player} {count}" for player, count in totals[totals > 1].items()]


def draw_corners(figure: Figure, side: str, paths: pd.DataFrame, counts: pd.DataFrame, players: pd.DataFrame) -> None:
    left, right = CORNER_LEFT[side], CORNER_LEFT[side] + BLOCK_WIDTH
    row = counts.loc[side]
    landings = paths[(paths["side"] == side) & paths["last"]].copy()
    if len(landings) != row["corners"] or landings["with_shot"].sum() != row["with_shot"]:
        raise ValueError(f"The map does not show every corner: {side}")
    if side == AGAINST:
        landings["end_x"], landings["end_y"] = rival_to_england_view(landings["end_x"], landings["end_y"])
    shown = landings[landings["end_x"].between(*CORNER_X[side]) & landings["end_y"].between(*CORNER_Y)]
    hidden = len(landings) - len(shown)
    name, first_team, first_touch = TITLES[side]
    detail = "Where the ball lands" if side == FOR else f"{row['most_opponent_corners']} of {row['corners']} from {row['most_opponent']}"
    fitted_heading(figure, left, 0.625, right, f"{name}: {first_team} touch first in {row[first_touch]} of {row['corners']}", detail)
    ax = part_pitch(figure, (left - 0.003, PITCH_BOTTOM, PITCH_WIDTH_SHARE, PITCH_HEIGHT), CORNER_X[side], CORNER_Y)
    colours = shown["first_touch"].map(TOUCH_COLOURS).fillna(OTHERS)
    shots = shown[shown["with_shot"]]
    ax.scatter(shown["end_x"], shown["end_y"], s=70, c=colours, alpha=0.8, edgecolors=WHITE, linewidth=0.9, zorder=5)
    ax.scatter(shots["end_x"], shots["end_y"], s=165, facecolors="none", edgecolors=colours[shots.index], linewidth=1.5, zorder=6)
    if side == FOR:
        arrow_note(ax, "England attack", 59.5, 115, 118.5)
    else:
        arrow_note(ax, "Rivals attack", 59.5, 5, 1.5)
    part = players[players["side"] == side]
    roles = {role: part[part["role"] == role] for role in ("taker", "first_touch")}
    if roles["first_touch"]["corners"].sum() != row["england"] or (side == FOR and roles["taker"]["corners"].sum() != row["corners"]):
        raise ValueError(f"The players do not add up to the corners: {side}")
    side_x = ax.get_position().x1 + SIDE_GAP
    y = PITCH_BOTTOM + PITCH_HEIGHT - 0.012
    for role, label in (("first_touch", "England first"), ("taker", "Takers")):
        if roles[role].empty:
            continue
        for line, weight in ((label, SEMIBOLD), *((name, 400) for name in name_list(roles[role]))):
            check_fits(line, SMALL, side_x, right, weight)
            figure.text(side_x, y, line, fontsize=SMALL, fontweight=weight, va="center")
            y -= LINE_STEP
        y -= LINE_STEP / 2
    figure.text(side_x, PITCH_BOTTOM + 0.012, f"{hidden} outside view", fontsize=SMALL, color=SECONDARY, va="bottom", linespacing=1.1)
    print(f"{side}: {hidden} of {len(landings)} corners outside the view")


def draw_fouled(figure: Figure, players: pd.DataFrame, summary: pd.DataFrame) -> None:
    cases, middle, final = (int(single(summary, zone=zone)["free_kicks"]) for zone in ("all", "middle_third", "final_third"))
    if players["free_kicks"].sum() != cases:
        raise ValueError("The fouled players do not add up to the free kicks")
    shown = players.head(TOP_PLAYERS)
    fitted_heading(figure, RIGHT_COLUMN, 0.625, PAGE_RIGHT, f"{shown['player'].iloc[0].split()[-1]} is fouled most", f"Of {cases} attacking free kicks")
    ax = figure.add_axes((RIGHT_COLUMN, 0.2, PAGE_RIGHT - RIGHT_COLUMN, 0.375))
    ax.axis("off")
    for y, player in enumerate(shown.itertuples()):
        ax.barh(y + 0.22, cases, height=0.1, color=LINE)
        ax.barh(y + 0.22, player.free_kicks, height=0.1, color=ENGLAND)
        ax.text(0, y - 0.13, player.player.split()[-1], fontsize=BODY_SIZE, va="center")
        ax.text(cases, y - 0.13, str(player.free_kicks), fontsize=BODY_SIZE, fontweight=SEMIBOLD, color=ENGLAND, ha="right", va="center")
    ax.set_xlim(0, cases)
    ax.set_ylim(len(shown) - 0.6, -0.3)
    place = f"{middle} middle third, {final} final third"
    check_fits(place, SMALL, RIGHT_COLUMN, PAGE_RIGHT)
    figure.text(RIGHT_COLUMN, 0.165, place, fontsize=SMALL, color=SECONDARY, va="center")


def build() -> Figure:
    summary, teams, paths, players, fouled = (
        read(f"{PREFIX}_{name}") for name in ("free_kick_summary", "free_kick_teams", "corner_paths", "corner_players", "free_kick_players")
    )
    counts = read(f"{PREFIX}_corner_counts").set_index("side")
    row = single(summary, zone="all")
    figure = create_page(
        "No corner goals either way; England win many free kicks",
        "Too few corners for a pattern",
        checked_scope(
            "Corners include extra time; shots within 14 seconds.",
            f"Free kicks: normal time. Median: the other {int(row['teams']) - 1} teams. Less certain: few cases.",
        ),
        10,
    )
    figure_row(figure, figures(summary, teams, counts, read("goalkeeper_penalties")))
    draw_corners(figure, FOR, paths, counts, players)
    draw_corners(figure, AGAINST, paths, counts, players)
    dot_legend(
        figure, PAGE_LEFT, 0.108,
        (DotKey("England first", ENGLAND), DotKey("rival first", RIVAL), DotKey("nobody", OTHERS), DotKey("ended in a shot", "none", SECONDARY)),
    )
    draw_fouled(figure, fouled, summary)
    return figure


def main() -> None:
    publish(build, 10)


if __name__ == "__main__":
    main()
