import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patheffects import withStroke

from report_data import read, single
from report_lineup import (
    LEFT_BACKS,
    MAIN_SHAPE,
    SWAPPED,
    named_places,
    read_lineup,
    usual_eleven,
)
from report_v4_style import (
    BACKGROUND,
    COLUMN_STEPS,
    ENGLAND,
    LESS_CERTAIN,
    LINE,
    MEDIUM,
    OTHERS,
    PAGE_LEFT,
    PAGE_RIGHT,
    SECONDARY,
    SMALL,
    PlainFigure,
    clear_axes,
    create_page,
    full_pitch,
    heading,
    leave_uncounted,
    plain_figures,
    publish,
)

OTHER_SHAPE = "3-4-2-1"
SAME_ELEVEN = ("Slovakia", "Netherlands")
FINAL = "Final"
BACK_LINE = {MAIN_SHAPE: ("LB", "LCB", "RCB", "RB"), OTHER_SHAPE: ("LCB", "CB", "RCB")}
DOUBT_SLOT = "LB"
RIGHT_COLUMN = PAGE_LEFT + 2 * COLUMN_STEPS[3]
PITCH_RECTS = {MAIN_SHAPE: (PAGE_LEFT - 0.003, 0.115, 0.52, 0.46), OTHER_SHAPE: (RIGHT_COLUMN - 0.002, 0.334, 0.27, 0.241)}
DOT_SIZES = {MAIN_SHAPE: 190, OTHER_SHAPE: 60}
NAME_SIZES = {MAIN_SHAPE: 11.5, OTHER_SHAPE: 8.5}
NAME_GAPS = {MAIN_SHAPE: 4.2, OTHER_SHAPE: 5.2}
ABOVE, BELOW, RIGHT_SIDE, LEFT_SIDE = (0, -1), (0, 1), (1, 0), (-1, 0)
UPPER_RIGHT, LOWER_RIGHT = (1, -0.4), (1, 0.4)
NAME_SIDES = {
    MAIN_SHAPE: {"LDM": ABOVE, "CAM": RIGHT_SIDE, "LW": RIGHT_SIDE, "CF": RIGHT_SIDE, "RW": RIGHT_SIDE, "LB": ABOVE, "LCB": LEFT_SIDE, "RCB": LEFT_SIDE},
    OTHER_SHAPE: {"LDM": LEFT_SIDE, "LAM": RIGHT_SIDE, "CF": UPPER_RIGHT, "LWB": RIGHT_SIDE, "RWB": RIGHT_SIDE, "RAM": LOWER_RIGHT, "LCB": ABOVE, "CB": LEFT_SIDE},
}
CODES = {"Serbia": "SRB", "Denmark": "DEN", "Slovenia": "SVN", "Slovakia": "SVK", "Switzerland": "SUI", "Netherlands": "NED", "Spain": "ESP"}
GRID_NAMES_WIDTH = 0.1


def elevens() -> dict[str, pd.DataFrame]:
    starters, probable = read_lineup("starting_xi"), read_lineup("probable_xi")
    first, second = (starters[starters["opponent"] == opponent] for opponent in SAME_ELEVEN)
    if (set(first["formation"]), set(second["formation"])) != ({MAIN_SHAPE}, {OTHER_SHAPE}):
        raise ValueError("The two shapes are not the ones of the two matches")
    if set(first["player_full"]) != set(second["player_full"]):
        raise ValueError(f"The elevens against {' and '.join(SAME_ELEVEN)} are different")
    doubt = single(probable, status="doubt")
    if (doubt["slot"], doubt["player"], doubt["alternative"]) != (DOUBT_SLOT, *LEFT_BACKS):
        raise ValueError("The doubt is not Shaw or Trippier at left-back")
    final = starters[starters["stage"] == FINAL]
    for player, (final_slot, _) in SWAPPED.items():
        single(final, player=player, slot=final_slot)
    return {MAIN_SHAPE: usual_eleven(probable), OTHER_SHAPE: second}


def match_codes(shape: str, starts: int) -> str:
    starters = read_lineup("starting_xi")
    opponents = starters[starters["formation"] == shape].drop_duplicates("opponent").sort_values("match_date")["opponent"]
    if len(opponents) != starts:
        raise ValueError(f"{shape}: the starting elevens and the formation table count different matches")
    return ", ".join(CODES[opponent] for opponent in opponents)


def draw_shape(figure: Figure, shape: str, eleven: pd.DataFrame, slots: pd.DataFrame) -> Axes:
    ax = full_pitch(figure, PITCH_RECTS[shape])
    places = named_places(eleven, slots, shape)
    line = places.set_index("slot").loc[list(BACK_LINE[shape])]
    ax.plot(line["x"], line["y"], color=OTHERS, linewidth=4 if shape == MAIN_SHAPE else 2.5, solid_capstyle="round", zorder=2)
    for row in places.itertuples():
        doubt = shape == MAIN_SHAPE and row.slot == DOUBT_SLOT
        right, down = NAME_SIDES[shape].get(row.slot, BELOW)
        gap = NAME_GAPS[shape]
        ax.scatter([row.x], [row.y], s=DOT_SIZES[shape], color=BACKGROUND if doubt else ENGLAND, edgecolors=ENGLAND if doubt else BACKGROUND, linewidth=1.8 if doubt else 1, zorder=4)
        text = ax.text(
            row.x + right * gap * 0.7, row.y + down * gap, " or ".join(LEFT_BACKS) if doubt else row.player, fontsize=NAME_SIZES[shape], fontweight=MEDIUM,
            ha={1: "left", 0: "center", -1: "right"}[right], va="center", zorder=3, path_effects=[withStroke(linewidth=3, foreground=BACKGROUND)],
        )
        leave_uncounted(text)
    return ax


def draw_shared_places(figure: Figure, table: pd.DataFrame, starts: pd.Series) -> None:
    matches = table.drop_duplicates("opponent").sort_values("match_date")["opponent"].tolist()
    shared = starts[starts < len(matches)].sort_values(ascending=False, kind="stable")
    always = int((starts == len(matches)).sum())
    heading(figure, RIGHT_COLUMN, 0.303, f"{len(shared)} players shared the other {11 - always} places")
    width = PAGE_RIGHT - RIGHT_COLUMN
    ax = figure.add_axes((RIGHT_COLUMN + GRID_NAMES_WIDTH, 0.088, width - GRID_NAMES_WIDTH, 0.176))
    clear_axes(ax)
    for x, opponent in enumerate(matches):
        leave_uncounted(ax.text(x, -1, CODES[opponent], fontsize=8.5, color=SECONDARY, ha="center", va="center"))
        for y, player in enumerate(shared.index):
            row = single(table, opponent=opponent, player=player)
            colour, size = (ENGLAND, 62) if row["started"] else (OTHERS, 62) if row["minutes"] > 0 else (LINE, 6)
            ax.scatter([x], [y], s=size, color=colour, linewidth=0)
    for y, player in enumerate(shared.index):
        leave_uncounted(ax.text(-GRID_NAMES_WIDTH / (width - GRID_NAMES_WIDTH), y, player, transform=ax.get_yaxis_transform(), fontsize=SMALL, va="center"))
    ax.set_xlim(-0.5, len(matches) - 0.5)
    ax.set_ylim(len(shared) - 0.5, -1.5)
    ax.set_xticks([])
    ax.set_yticks([])


def draw_grid_key(figure: Figure) -> None:
    ax = figure.add_axes((RIGHT_COLUMN, 0.268, PAGE_RIGHT - RIGHT_COLUMN, 0.02))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(-1, 1)
    for x, colour, name in ((0.015, ENGLAND, "started"), (0.22, OTHERS, "came on")):
        ax.scatter([x], [0], s=40, color=colour, linewidth=0)
        ax.text(x + 0.025, 0, name, fontsize=SMALL, color=SECONDARY, va="center")


def draw_direction(ax: Axes) -> None:
    ax.annotate("", (44, 76), (22, 76), arrowprops={"arrowstyle": "-|>", "color": SECONDARY, "linewidth": 1})
    ax.text(20.5, 76, "England attack", fontsize=SMALL, color=SECONDARY, ha="right", va="center")


def build() -> Figure:
    table, slots, formations = read("v3_p02_starters"), read_lineup("slot_locations"), read_lineup("formations")
    matches = table["opponent"].nunique()
    starts = table.groupby("player", sort=False)["started"].sum()
    if (starts == 0).any() or starts.sum() != 11 * matches:
        raise ValueError("The table no longer holds every starter")
    shape_starts = {shape: int(single(formations, formation=shape)["starts"]) for shape in (MAIN_SHAPE, OTHER_SHAPE)}
    figure = create_page(
        f"Same names, two shapes: {MAIN_SHAPE} and {OTHER_SHAPE}",
        f"The same eleven started in both, against {SAME_ELEVEN[0]} and the {SAME_ELEVEN[1]}",
        (
            f"{matches} matches, extra time included. Dots on the pitch: average position on the ball. Shapes coded by StatsBomb.",
            "Bellingham and Foden swapped places in the final. No data on injuries or bans.",
        ),
        2,
    )
    plain_figures(
        figure,
        (
            PlainFigure(f"{shape_starts[MAIN_SHAPE]} of {matches}", f"matches started in {MAIN_SHAPE}"),
            PlainFigure(str(int((starts == matches).sum())), f"players started all {matches} matches"),
            PlainFigure(str(len(starts)), "players started at least one"),
        ),
    )
    heading(figure, PAGE_LEFT, 0.625, f"{MAIN_SHAPE}, a back four", f"{shape_starts[MAIN_SHAPE]} matches")
    heading(figure, RIGHT_COLUMN, 0.625, f"{OTHER_SHAPE}, a back three", f"{shape_starts[OTHER_SHAPE]} matches ({match_codes(OTHER_SHAPE, shape_starts[OTHER_SHAPE])}) · {LESS_CERTAIN}")
    for shape, eleven in elevens().items():
        ax = draw_shape(figure, shape, eleven, slots)
        if shape == MAIN_SHAPE:
            draw_direction(ax)
    draw_shared_places(figure, table, starts)
    draw_grid_key(figure)
    return figure


def main() -> None:
    publish(build, 2)


if __name__ == "__main__":
    main()
