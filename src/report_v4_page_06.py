import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure

from possession_style_extras import LONG_POSSESSION_PASSES
from report_data import england_rank, read, single
from report_v4_parts_b import cropped_pitch, percent
from report_v4_style import (
    BACKGROUND,
    BODY_SIZE,
    COLUMN_STEPS,
    ENGLAND,
    LESS_CERTAIN,
    LESS_CERTAIN_KEY,
    MEDIUM,
    OTHERS,
    PAGE_LEFT,
    PAGE_RIGHT,
    SECONDARY,
    SEMIBOLD,
    SMALL,
    KeyFigure,
    create_page,
    heading,
    key_figures,
    publish,
)
from set_piece_common import REACH_THIRD_SECONDS
from v3_p06_shots import CHANCE, LONG, OTHER, OUTSIDE, QUICK, SET_PIECE, SOURCES, VOLUME

MAP_RECT = (PAGE_LEFT, 0.1, 0.3, 0.477)
MAP_X, MAP_Y = (82, 120.8), (63.5, 14.5)
AREA_PER_XG = 1500
KEY_X = 0.372
SIZE_KEY = (0.05, 0.25, 0.5)
NO_GOAL = to_rgba(ENGLAND, 0.07)
SOURCES_X, PLAYERS_X = (PAGE_LEFT + column * COLUMN_STEPS[4] for column in (2, 3))
COLUMN_WIDTH = PAGE_RIGHT - PLAYERS_X
SHOWN_PLAYERS = 8
PREFIX = "v3_p06"
NAMES_WIDTH = 0.088
FOCUS = "Trippier"
KEY_LABELS = {
    VOLUME: "shots per match",
    CHANCE: "chance of scoring per shot (xG)",
    LONG: f"of shots follow {LONG_POSSESSION_PASSES}+ passes",
    OUTSIDE: "of shots from outside the box",
}
SOURCE_NAMES = {
    LONG: f"After {LONG_POSSESSION_PASSES}+ passes",
    SET_PIECE: "After a set piece",
    QUICK: f"Quick: within {REACH_THIRD_SECONDS:.0f} s",
    OTHER: "Slower, shorter moves",
}


def number(metric: str, value: float) -> str:
    return f"{value:.0f}" if metric == VOLUME else percent(value)


def figures(summary: pd.DataFrame, teams: pd.DataFrame) -> tuple[KeyFigure, ...]:
    items = []
    for metric, label in KEY_LABELS.items():
        row = summary.loc[metric]
        if england_rank(teams[teams["metric"] == metric].set_index("team")["value"]) != row["rank"]:
            raise ValueError(f"{metric}: the team table and the summary disagree")
        items.append(KeyFigure(number(metric, row["value"]), label, number(metric, row["median"]), int(row["rank"]), int(row["teams"])))
    return tuple(items)


def draw_map_key(figure: Figure, counts: pd.DataFrame) -> None:
    for y, name, group in ((0.55, "Outside the box", "outside_box"), (0.47, "In the box", "in_box")):
        figure.text(KEY_X, y, name, fontsize=BODY_SIZE, fontweight=MEDIUM, va="center")
        figure.text(KEY_X, y - 0.026, f"{counts.loc[group, 'shots']} shots, {counts.loc[group, 'goals']} goals", fontsize=SMALL, color=SECONDARY, va="center")
    ax = figure.add_axes((KEY_X, 0.13, 0.12, 0.27))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(5, 0)
    dots = [(y, xg, NO_GOAL, ENGLAND, percent(xg)) for y, xg in zip((0.4, 1.2, 2.3), SIZE_KEY, strict=True)]
    for y, xg, fill, edge, text in (*dots, (3.4, 0.1, ENGLAND, BACKGROUND, "goal")):
        ax.scatter([0.15], [y], s=AREA_PER_XG * xg, facecolor=fill, edgecolor=edge, linewidth=0.6, clip_on=False)
        ax.text(0.36, y, text, fontsize=SMALL, color=SECONDARY, va="center")
    ax.annotate("", (0.98, 4.7), (0.68, 4.7), arrowprops={"arrowstyle": "-|>", "color": SECONDARY, "linewidth": 1})
    ax.text(0, 4.7, "England attack", fontsize=SMALL, color=SECONDARY, va="center")


def draw_map(figure: Figure, shots: pd.DataFrame, counts: pd.DataFrame) -> None:
    everything = counts.loc["all"]
    if len(shots) != everything["shots"] or shots["goal"].sum() != everything["goals"]:
        raise ValueError("The map does not show every shot and goal")
    if not shots["x"].between(*MAP_X).all() or not shots["y"].between(*MAP_Y[::-1]).all():
        raise ValueError("A shot falls outside the map")
    heading(figure, PAGE_LEFT, 0.625, f"{len(shots)} shots, {everything['goals']} goals", "size: chance of scoring")
    ax = cropped_pitch(figure, MAP_RECT, MAP_X, MAP_Y)
    for goal, fill, edge, order in ((False, NO_GOAL, ENGLAND, 3), (True, ENGLAND, BACKGROUND, 4)):
        part = shots[shots["goal"] == goal].sort_values("xg", ascending=False)
        ax.scatter(part["x"], part["y"], s=AREA_PER_XG * part["xg"], facecolor=fill, edgecolor=edge, linewidth=0.6, zorder=order)
    draw_map_key(figure, counts)


def draw_sources(figure: Figure, summary: pd.DataFrame) -> None:
    rows = summary.loc[list(SOURCES)]
    heading(figure, SOURCES_X, 0.625, "Where shots come from", "% of shots")
    ax = figure.add_axes((SOURCES_X, 0.1, COLUMN_WIDTH, 0.47))
    ax.axis("off")
    ax.set_xlim(0, rows[["value", "median"]].to_numpy().max() * 1.17)
    ax.set_ylim(len(rows) - 0.05, 0)
    for y, (metric, row) in enumerate(rows.iterrows()):
        ax.text(0, y + 0.13, SOURCE_NAMES[metric], fontsize=BODY_SIZE, va="center")
        prefix = "median " if y == 0 else ""
        for offset, value, text, colour, text_colour, weight in (
            (0.36, row["value"], percent(row["value"]), ENGLAND, ENGLAND, SEMIBOLD),
            (0.56, row["median"], f"{prefix}{percent(row['median'])}", OTHERS, SECONDARY, MEDIUM),
        ):
            ax.barh(y + offset, value, height=0.17, color=colour)
            ax.text(value + 0.012, y + offset, text, fontsize=SMALL, fontweight=weight, color=text_colour, va="center")


def draw_players(figure: Figure, players: pd.DataFrame, creators: pd.DataFrame) -> None:
    shown, rest = players.head(SHOWN_PLAYERS), players.iloc[SHOWN_PLAYERS:]
    if shown["total"].min() <= rest["total"].max():
        raise ValueError("The list leaves out a player level with the last one shown")
    if not shown["created"].equals(shown["player"].map(creators.set_index("creator")["created"])):
        raise ValueError("The two tables of shots created disagree")
    heading(figure, PLAYERS_X, 0.625, "Who shoots, who creates")
    figure.text(PLAYERS_X, 0.598, "own shots", fontsize=SMALL, fontweight=SEMIBOLD, color=ENGLAND, va="center")
    figure.text(PLAYERS_X + 0.063, 0.598, "shots created", fontsize=SMALL, color=SECONDARY, va="center")
    ax = figure.add_axes((PLAYERS_X + NAMES_WIDTH, 0.19, COLUMN_WIDTH - NAMES_WIDTH, 0.385))
    ax.axis("off")
    ax.set_xlim(0, shown["total"].max())
    ax.set_ylim(len(shown) - 0.5, -0.5)
    for y, player in enumerate(shown.itertuples()):
        ax.barh(y, player.shots, height=0.55, color=ENGLAND)
        ax.barh(y, player.created, left=player.shots, height=0.55, color=OTHERS)
        ax.text(player.shots / 2, y, player.shots, fontsize=SMALL, color=BACKGROUND, ha="center", va="center")
        ax.text(player.shots + player.created / 2, y, player.created, fontsize=SMALL, ha="center", va="center")
        ax.text(-NAMES_WIDTH / (COLUMN_WIDTH - NAMES_WIDTH), y, player.player, transform=ax.get_yaxis_transform(), fontsize=SMALL, va="center")
    own = single(creators, creator=FOCUS)
    if own["free_kick"] or own["throw_in"]:
        raise ValueError("The note names only corners and open play")
    figure.text(
        PLAYERS_X, 0.137, f"{FOCUS}'s {own['created']}: {own['corner']} from corners,\n{own['open_play']} from open-play passes", fontsize=SMALL, color=SECONDARY, va="center",
        linespacing=0.75,
    )


def build() -> Figure:
    summary, counts = read(f"{PREFIX}_summary").set_index("metric"), read(f"{PREFIX}_counts").set_index("group").astype("Int64")
    creators = read("v4_p06_creators")
    long_row, volume = summary.loc[LONG], summary.loc[VOLUME]
    if long_row["rank"] != 1 or not 0.45 < long_row["value"] < 0.5 or volume["value"] >= volume["median"]:
        raise ValueError("The title or the subtitle no longer describes the data")
    if not summary["less_certain"].all():
        raise ValueError("The note says that every comparison on the page is less certain")
    figure = create_page(
        "Nearly half of England's shots follow long passing moves",
        f"All comparisons with other teams: {LESS_CERTAIN}",
        (
            f"7 matches, normal time, no penalties. Median: the other {long_row['teams'] - 1} teams.",
            f"Created: last pass before the shot. {LESS_CERTAIN_KEY}",
        ),
        6,
    )
    key_figures(figure, figures(summary, read(f"{PREFIX}_teams")))
    draw_map(figure, read(f"{PREFIX}_shots"), counts)
    draw_sources(figure, summary)
    draw_players(figure, read(f"{PREFIX}_players"), creators)
    return figure


def main() -> None:
    publish(build, 6)


if __name__ == "__main__":
    main()
