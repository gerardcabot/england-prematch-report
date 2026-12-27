from dataclasses import dataclass

import pandas as pd
from matplotlib.figure import Figure

from england_positions import TEAM
from report_data import LEAD, england_rank, label_of, label_row, ordinal, read, single
from report_v4_style import (
    BODY_SIZE,
    COLUMN_STEPS,
    ENGLAND,
    HEADING_SIZE,
    LESS_CERTAIN,
    LESS_CERTAIN_KEY,
    MEDIUM,
    PAGE_LEFT,
    PAGE_RIGHT,
    SECONDARY,
    SEMIBOLD,
    SMALL,
    PlainFigure,
    check_fits,
    create_page,
    dot_strip,
    plain_figures,
    publish,
)

FIRST_ROW_Y, ROW_STEP = 0.622, 0.077
SENTENCE_X, VALUE_X, STRIP_X, STRIP_END = 0.095, 0.47, 0.505, 0.89
NULL_X = PAGE_LEFT + 3 * COLUMN_STEPS[4]
RESULTS_Y = 0.222


@dataclass(frozen=True)
class Finding:
    sentence: str
    detail: str
    metric: str
    page: int
    teams: str
    summary: str
    filters: tuple[tuple[str, str], ...]
    value_column: str = "value"
    scale: float = 100
    suffix: str = "%"


FINDINGS = (
    Finding("Long spells on the ball", "possessions with 10+ passes", "possessions_10_plus_passes", 3, "v3_p03_teams", "v3_p03_summary", (("metric", "possessions_10_plus_passes"),)),
    Finding("Few fast attacks", "ball wins reaching the final third in 15 s", "ball_wins_reach_final_third", 3, "v3_p03_teams", "v3_p03_summary", (("metric", "ball_wins_reach_final_third"),)),
    Finding("Hard to dribble past", "tackle attempted, not dribbled past", "tackles_v_dribbled_past", 8, "v3_p03_teams", "v3_p03_summary", (("metric", "tackles_v_dribbled_past"),)),
    Finding("Arrivals down their right", "of final-third entries", "entries_end_wide_right", 5, "lanes_profile_teams", "lanes_profile_summary", (("metric", "final_third_entries"), ("side", "right"))),
    Finding("Many attacking free kicks won", "per 100 possessions", "attacking_free_kicks_per_100", 10, "v3_p10_free_kick_teams", "v3_p10_free_kick_summary", (("zone", "all"),), "per_100", 1, ""),
)


def finding_values(finding: Finding) -> tuple[pd.Series, pd.Series]:
    teams, filters = read(finding.teams), dict(finding.filters)
    for column, wanted in filters.items():
        teams = teams[teams[column] == wanted]
    values = teams.set_index("team")[finding.value_column]
    entry = single(read(finding.summary), **filters)
    expected = (entry[finding.value_column], entry["median"], label_row(finding.metric)["value"])
    if any(abs(own - other) > 1e-9 for own, other in zip((values[TEAM], values.drop(TEAM).median(), values[TEAM]), expected, strict=True)):
        raise ValueError(f"{finding.metric}: the team table, the summary and the label catalogue disagree")
    if england_rank(values) != entry["rank"] or len(values) != entry["teams"]:
        raise ValueError(f"{finding.metric}: the rank of the team table and the summary disagree")
    return entry, values * finding.scale


def draw_findings(figure: Figure) -> None:
    for position, finding in enumerate(FINDINGS):
        entry, values = finding_values(finding)
        y = FIRST_ROW_Y - position * ROW_STEP
        typical = entry["median"] * finding.scale
        note = f" · {LESS_CERTAIN}" if label_of(finding.metric) == LEAD else ""
        detail = f"{finding.detail}{note}"
        check_fits(finding.sentence, HEADING_SIZE, SENTENCE_X, VALUE_X - 0.05, SEMIBOLD)
        check_fits(detail, SMALL, SENTENCE_X, VALUE_X - 0.05)
        figure.text(PAGE_LEFT, y + 0.004, str(position + 1), fontsize=20, fontweight=SEMIBOLD, color=ENGLAND, va="center")
        figure.text(SENTENCE_X, y + 0.012, finding.sentence, fontsize=HEADING_SIZE, fontweight=SEMIBOLD, va="center")
        figure.text(SENTENCE_X, y - 0.015, detail, fontsize=SMALL, color=SECONDARY, va="center")
        figure.text(VALUE_X, y + 0.009, f"{values[TEAM]:.0f}{finding.suffix}", fontsize=20, fontweight=SEMIBOLD, color=ENGLAND, ha="right", va="center")
        figure.text(VALUE_X, y - 0.018, ordinal(int(entry["rank"])), fontsize=SMALL, color=SECONDARY, ha="right", va="center")
        dot_strip(figure.add_axes((STRIP_X, y - 0.009, STRIP_END - STRIP_X, 0.03)), values, typical)
        figure.text((STRIP_X + STRIP_END) / 2, y - 0.018, f"median {typical:.0f}{finding.suffix}", fontsize=SMALL, color=SECONDARY, ha="center", va="center")
        figure.text(PAGE_RIGHT, y + 0.006, f"p. {finding.page}", fontsize=SMALL, color=SECONDARY, ha="right", va="center")


def draw_results(figure: Figure, matches: pd.DataFrame) -> None:
    step = (NULL_X - PAGE_LEFT - 0.02) / len(matches)
    for position, match in enumerate(matches.itertuples()):
        x = PAGE_LEFT + position * step
        check_fits(match.opponent, SMALL, x, x + step)
        figure.text(x, RESULTS_Y, match.opponent, fontsize=SMALL, color=SECONDARY, va="center")
        figure.text(x, RESULTS_Y - 0.035, f"{match.goals_for}-{match.goals_against}", fontsize=16, fontweight=SEMIBOLD, va="center")
        if pd.notna(match.shootout_for):
            figure.text(x, RESULTS_Y - 0.09, f"{match.shootout_for:.0f}-{match.shootout_against:.0f} pens", fontsize=SMALL, color=SECONDARY, va="center")
        figure.text(x, RESULTS_Y - 0.066, f"{'xG ' if position == 0 else ''}{match.xg_for:.1f}–{match.xg_against:.1f}", fontsize=SMALL, color=SECONDARY, va="center")


def draw_not_found(figure: Figure) -> None:
    outcomes = read("v3_p04_press_outcomes")
    own, rival = (single(outcomes, outcome=name) for name in ("england_shot", "rival_shot_next"))
    if own["n"] != rival["n"]:
        raise ValueError("The two counts of the pressed possessions have a different total")
    figure.text(NULL_X, RESULTS_Y, "Not found: that pressing", fontsize=BODY_SIZE, fontweight=MEDIUM, va="center")
    figure.text(NULL_X, RESULTS_Y - 0.024, "England high pays", fontsize=BODY_SIZE, fontweight=MEDIUM, va="center")
    figure.text(NULL_X, RESULTS_Y - 0.055, f"{own['n']:.0f} pressed possessions: England", fontsize=SMALL, color=SECONDARY, va="center")
    figure.text(NULL_X, RESULTS_Y - 0.077, f"shot in {own['count']:.0f}, rivals shot next in {rival['count']:.0f}", fontsize=SMALL, color=SECONDARY, va="center")
    figure.text(PAGE_RIGHT, RESULTS_Y, "p. 4", fontsize=SMALL, color=SECONDARY, ha="right", va="center")


def build() -> Figure:
    matches = read("v3_p01_matches")
    shapes = matches["formation"].value_counts()
    others = int(single(read("v3_p03_summary"), metric=FINDINGS[0].metric)["teams"]) - 1
    figure = create_page(
        f"{TEAM}: long, slow attacks; hard to dribble past",
        f"What sets the beaten finalists apart from the other {others} teams",
        (
            f"Normal time; goals and xG add extra time, not shoot-outs. Median: the other {others} teams. 1st = highest.",
            f"Rival and score not controlled. {LESS_CERTAIN_KEY}",
        ),
        1,
    )
    plain_figures(
        figure,
        (
            PlainFigure(str(len(matches)), "matches"),
            PlainFigure(str(matches["goals_for"].sum()), "goals for"),
            PlainFigure(str(matches["goals_against"].sum()), "goals against"),
            PlainFigure(str(shapes.index[0]), f"in {shapes.iloc[0]} of {len(matches)} matches"),
        ),
    )
    draw_findings(figure)
    draw_results(figure, matches)
    draw_not_found(figure)
    return figure


def main() -> None:
    publish(build, 1)


if __name__ == "__main__":
    main()
