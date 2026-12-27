from dataclasses import dataclass

import pandas as pd
from matplotlib.figure import Figure

from build_up import PROCESSED_DIR
from england_positions import TEAM
from report_data import LEAD, england_rank, label_of, label_row, ordinal, single
from report_v4_parts_b import percent
from report_v4_style import (
    BACKGROUND,
    BODY_SIZE,
    COLUMN_STEPS,
    ENGLAND,
    HEADING_SIZE,
    LESS_CERTAIN,
    LESS_CERTAIN_KEY,
    LINE,
    MEDIUM,
    OTHERS,
    PAGE_LEFT,
    PAGE_RIGHT,
    SECONDARY,
    SEMIBOLD,
    SMALL,
    KeyFigure,
    clear_axes,
    create_page,
    dot_strip,
    heading,
    key_figures,
    publish,
)

LONG_SPELLS, FAST_ATTACKS = "possessions_10_plus_passes", "ball_wins_reach_final_third"
KEY_LABELS = {
    LONG_SPELLS: "of possessions have 10+ passes",
    FAST_ATTACKS: "of ball wins become fast attacks",
    "tackles_v_dribbled_past": "tackle attempted, not dribbled past",
    "crosses_share": "of final-third passes are crosses",
}
NAMED = {"Spain": (0.7, 0), "France": (0.7, 0), "Germany": (0.7, 0), "Portugal": (0.7, 0), "Italy": (0.7, 0), "Netherlands": (-0.9, 0)}
STRIP_X = PAGE_LEFT + 3 * COLUMN_STEPS[4]
STRIP_WIDTH = PAGE_RIGHT - STRIP_X


@dataclass(frozen=True)
class Strip:
    metric: str
    name: str
    scale: float = 100
    number_format: str = "{:.0f}%"


STRIPS = (
    Strip("short_build_ups_challenged", "Rival short build-ups challenged"),
    Strip("xg_for_open_play", "Open-play xG per 90", 1, "{:.1f}"),
    Strip("xg_against_open_play", "Open-play xG against per 90", 1, "{:.1f}"),
)


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / f"v3_p03_{name}.csv", keep_default_na=False)


def values_of(metric: str, summary: pd.DataFrame, teams: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    entry = single(summary, metric=metric)
    values = teams[teams["metric"] == metric].set_index("team")["value"]
    if abs(values.drop(TEAM).median() - entry["median"]) > 1e-9 or england_rank(values) != entry["rank"]:
        raise ValueError(f"{metric}: the team table and the summary disagree")
    return entry, values


def figures(summary: pd.DataFrame, teams: pd.DataFrame) -> tuple[KeyFigure, ...]:
    entries = {metric: values_of(metric, summary, teams)[0] for metric in KEY_LABELS}
    return tuple(
        KeyFigure(percent(entry["value"]), KEY_LABELS[metric], percent(entry["median"]), int(entry["rank"]), int(entry["teams"]), label_of(metric) == LEAD)
        for metric, entry in entries.items()
    )


def cloud_title(x: pd.Series, y: pd.Series) -> str:
    distance = (((x - x[TEAM]) / x.std()) ** 2 + ((y - y[TEAM]) / y.std()) ** 2).drop(TEAM)
    return f"England: many long possessions, few fast attacks; {distance.idxmin()} is closest"


def draw_cloud(figure: Figure, summary: pd.DataFrame, teams: pd.DataFrame) -> None:
    (x_entry, x), (y_entry, y) = (values_of(metric, summary, teams) for metric in (LONG_SPELLS, FAST_ATTACKS))
    x, y = x * 100, y * 100
    heading(figure, PAGE_LEFT, 0.625, cloud_title(x, y))
    ax = figure.add_axes((PAGE_LEFT + 0.025, 0.155, 0.585, 0.44))
    clear_axes(ax)
    ax.set_xlim(5, 36)
    ax.set_ylim(9, 43)
    ax.axvline(x_entry["median"] * 100, color=OTHERS, linewidth=0.9, linestyle=(0, (3, 3)), zorder=1)
    ax.axhline(y_entry["median"] * 100, color=OTHERS, linewidth=0.9, linestyle=(0, (3, 3)), zorder=1)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color(LINE)
    others = x.index.drop(TEAM)
    ax.scatter(x[others], y[others], s=42, color=OTHERS, edgecolors=BACKGROUND, linewidth=0.8, zorder=2)
    ax.scatter([x[TEAM]], [y[TEAM]], s=230, color=ENGLAND, edgecolors=BACKGROUND, linewidth=1.2, zorder=4)
    ax.text(x[TEAM] + 1, y[TEAM], TEAM, fontsize=HEADING_SIZE, fontweight=SEMIBOLD, color=ENGLAND, va="center", zorder=5)
    for team, (dx, dy) in NAMED.items():
        ax.text(x[team] + dx, y[team] + dy, team, fontsize=SMALL, color=SECONDARY, ha="left" if dx > 0 else "right", va="center", zorder=3)
    for corner_x, corner_y, name, align in ((5.5, 42, "short and fast", "left"), (35.8, 10.2, "long and slow", "right")):
        ax.text(corner_x, corner_y, name, fontsize=BODY_SIZE, fontweight=MEDIUM, color=SECONDARY, ha=align, va="center")
    ax.set_xticks([10, 20, 30], ["10%", "20%", "30%"])
    ax.set_yticks([10, 20, 30, 40], ["10%", "20%", "30%", "40%"])
    ax.set_xlabel("Possessions with 10+ passes", fontsize=SMALL, color=SECONDARY, labelpad=5)
    ax.set_ylabel("Fast attacks: final third in 15 s", fontsize=SMALL, color=SECONDARY, labelpad=5)


def draw_strips(figure: Figure, summary: pd.DataFrame, teams: pd.DataFrame) -> None:
    if any(single(summary, metric=strip.metric)["value"] >= single(summary, metric=strip.metric)["median"] for strip in STRIPS):
        raise ValueError("The heading says that England are below the median in all the strips")
    if any(label_of(strip.metric) != LEAD for strip in STRIPS):
        raise ValueError("The note covers all the strips: each one must be less certain")
    heading(figure, STRIP_X, 0.625, "Also below the median", LESS_CERTAIN)
    for position, strip in enumerate(STRIPS):
        entry, values = values_of(strip.metric, summary, teams)
        value, typical = entry["value"] * strip.scale, entry["median"] * strip.scale
        values = values * strip.scale
        top = 0.535 - position * 0.15
        figure.text(STRIP_X, top, strip.name, fontsize=BODY_SIZE, va="center")
        figure.text(STRIP_X + STRIP_WIDTH, top, strip.number_format.format(value), fontsize=HEADING_SIZE, fontweight=SEMIBOLD, color=ENGLAND, ha="right", va="center")
        ax = figure.add_axes((STRIP_X, top - 0.047, STRIP_WIDTH, 0.03))
        dot_strip(ax, values, typical)
        figure.text(STRIP_X, top - 0.057, f"{ordinal(int(entry['rank']))}", fontsize=SMALL, color=SECONDARY, va="center")
        figure.text(STRIP_X + STRIP_WIDTH / 2, top - 0.057, f"median {strip.number_format.format(typical)}", fontsize=SMALL, color=SECONDARY, ha="center", va="center")


def build() -> Figure:
    summary, teams = read("summary"), read("teams")
    matches = int(label_row(LONG_SPELLS)["matches_with_cases"])
    others = int(summary["teams"].iloc[0]) - 1
    figure = create_page(
        "England's style: long, slow attacks and few fast ones",
        f"England against the other {others} teams",
        (
            f"{matches} matches, normal time. Median (also the dashed lines): the other {others} teams. 1st = highest, not best.",
            f"Rival and score not controlled. {LESS_CERTAIN_KEY}",
        ),
        3,
    )
    key_figures(figure, figures(summary, teams))
    draw_cloud(figure, summary, teams)
    draw_strips(figure, summary, teams)
    return figure


def main() -> None:
    publish(build, 3)


if __name__ == "__main__":
    main()
