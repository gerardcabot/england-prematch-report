from math import sqrt

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

from build_up import METRES_PER_YARD, OPTA_LONG_PASS_METRES
from england_positions import TEAM
from report_data import LEAD, england_rank, ordinal, read, single
from report_v4_parts_b import attack_arrow, percent
from report_v4_style import (
    BACKGROUND,
    BODY_SIZE,
    COLUMN_STEPS,
    ENGLAND,
    FIGURE_SIZE,
    KEY_LABEL_Y,
    KEY_RANK_Y,
    KEY_TYPICAL_Y,
    KEY_VALUE_Y,
    LESS_CERTAIN,
    LINE,
    MEDIUM,
    PAGE_LEFT,
    PAGE_RIGHT,
    SECONDARY,
    SEMIBOLD,
    SMALL,
    create_page,
    full_pitch,
    heading,
    leave_uncounted,
    publish,
)

CARRY_LENGTH = "carry_mean_length"
MOST_BETWEEN = ("Foden", "Bellingham")
MOST_RECEIPTS = ("Stones", "Walker", "Rice")
FEWEST = "Kane"
NETWORK_RECT = (PAGE_LEFT - 0.003, 0.115, 0.5, 0.46)
DOT_AREA = 0.42
WIDTH_PER_PASS = 0.04
CURVE = 0.13
CURVE_OF = {"Trippier": -0.4}
NAME_OFFSETS = {
    "Pickford": (-8, 14, "center"),
    "Stones": (-14, -8, "right"),
    "Guehi": (0, 17, "center"),
    "Trippier": (0, 16, "center"),
    "Walker": (0, -18, "center"),
    "Rice": (0, -17, "center"),
    "Mainoo": (10, 0, "left"),
    "Saka": (14, 0, "left"),
    "Foden": (14, 0, "left"),
    "Bellingham": (-7, 21, "right"),
    "Kane": (9, 0, "left"),
}
LEADER_FROM = {"Bellingham": (1.0, 0.2)}
LEADER_WIDTH = 0.5
LIST_X, VALUE_X, TYPICAL_X = 0.585, 0.863, 0.904
FACT_X = LIST_X + 0.08
LIST_TOP, ROW_STEP, GROUP_STEP = 0.567, 0.0345, 0.037
FACT_TEXTS = {
    ("Stones", "passes_forward"): "passes forward",
    ("Kane", "passes_long"): f"passes long ({OPTA_LONG_PASS_METRES:.0f}+ m)",
    ("Trippier", CARRY_LENGTH): "average carry",
    ("Foden", "box_entry_share"): "of team's box entries",
    ("Mainoo", "receipts_final_third"): "receives in final third",
    ("Saka", "receipts_centre_lane"): "receives centrally",
    ("Walker", "receipts_centre_full_back"): "central, as full-back",
    ("Pickford", "own_third_pass_share"): "of own-third passes",
    ("Bellingham", "dribble_share"): "of team's dribbles",
    ("Guehi", "passes_forward"): "passes forward",
    ("Rice", "between_lines_receipt_rate"): "receives between lines",
}


def strip_values(fact: pd.Series, peers: pd.DataFrame) -> pd.Series:
    part = peers[peers["england_player"] == fact["player"]]
    index = [TEAM if team == TEAM else f"{team} {player}" for team, player in zip(part["team"], part["player"])]
    values = pd.Series(part["value"].to_numpy(float), index=index)
    if len(values) != fact["of"] or abs(values.drop(TEAM).median() - fact["peer_median"]) > 1e-9 or england_rank(values) != fact["rank"]:
        raise ValueError(f"{fact['player']}: the peers and the fact disagree")
    return values


def shown(value: float, metric: str) -> str:
    return f"{value * METRES_PER_YARD:.1f} m" if metric == CARRY_LENGTH else percent(value)


def draw_figures(figure: Figure, eleven: pd.DataFrame, between: pd.Series) -> None:
    receipts = eleven.set_index("player")["receipts"].sort_values(ascending=False)
    pair = eleven[eleven["player"].isin(MOST_BETWEEN)]["between_lines"]
    least = receipts.index[-2]
    note = f" · {LESS_CERTAIN}" if between["label"] == LEAD else ""
    items = (
        (f"{ordinal(int(between['rank']))} of {int(between['teams'])}", percent(between["value"]), "of receptions between lines", f"median {percent(between['median'])}{note}"),
        ("Top two", percent(pair.sum() / between["total"]), f"of those, by {' and '.join(MOST_BETWEEN)}", f"{pair.sum()} of {int(between['total'])}"),
        ("Most", f"{receipts.iloc[0]}", f"receptions by {receipts.index[0]}", f"{receipts.index[1]}, {receipts.index[2]}: {receipts.iloc[1]}"),
        ("Fewest", f"{receipts.iloc[-1]}", f"receptions by {receipts.index[-1]}", f"next: {least}, {receipts[least]}"),
    )
    for position, (top, value, label, detail) in enumerate(items):
        x = PAGE_LEFT + position * COLUMN_STEPS[4]
        figure.text(x, KEY_RANK_Y, top, fontsize=SMALL, fontweight=SEMIBOLD, color=ENGLAND, va="center")
        figure.text(x, KEY_VALUE_Y, value, fontsize=FIGURE_SIZE, fontweight=SEMIBOLD, va="center")
        figure.text(x, KEY_LABEL_Y, label, fontsize=BODY_SIZE, va="center")
        figure.text(x, KEY_TYPICAL_Y, detail, fontsize=SMALL, color=SECONDARY, va="center")


def draw_main_target(ax: Axes, start: pd.Series, end: pd.Series, passes: int, curve: float) -> None:
    ax.add_patch(
        FancyArrowPatch(
            (start["mean_x"], start["mean_y"]), (end["mean_x"], end["mean_y"]), connectionstyle=f"arc3,rad={curve}",
            arrowstyle="-|>", mutation_scale=7 + passes * WIDTH_PER_PASS, linewidth=max(passes * WIDTH_PER_PASS, 0.6), color=ENGLAND,
            shrinkA=0, shrinkB=sqrt(end["receipts"] * DOT_AREA) / 2 + 1, zorder=4,
        )
    )


def draw_network(figure: Figure, eleven: pd.DataFrame, pairs: pd.DataFrame) -> None:
    heading(figure, PAGE_LEFT, 0.625, "Stones and Walker find each other most", "size: receptions · blue: main target")
    ax = full_pitch(figure, NETWORK_RECT)
    nodes = eleven.set_index("player")
    inside = pairs[pairs["passer"].isin(nodes.index) & pairs["recipient"].isin(nodes.index)]
    links = inside.assign(link=[" ".join(sorted(link)) for link in zip(inside["passer"], inside["recipient"])])
    for link, passes in links.groupby("link")["passes"].sum().items():
        first, second = (nodes.loc[name] for name in link.split())
        ax.plot(
            [first["mean_x"], second["mean_x"]], [first["mean_y"], second["mean_y"]], color=LINE, alpha=0.45, linewidth=passes * WIDTH_PER_PASS / 3, zorder=2,
            solid_capstyle="round",
        )
    for pair in inside[inside["order"] == 1].itertuples():
        draw_main_target(ax, nodes.loc[pair.passer], nodes.loc[pair.recipient], pair.passes, CURVE_OF.get(pair.passer, CURVE))
    for player, node in nodes.iterrows():
        ax.scatter([node["mean_x"]], [node["mean_y"]], s=node["receipts"] * DOT_AREA, color=ENGLAND, edgecolors=BACKGROUND, linewidth=1, zorder=5)
        right, up, align = NAME_OFFSETS[player]
        leader = (
            {"arrowstyle": "-", "color": SECONDARY, "linewidth": LEADER_WIDTH, "relpos": LEADER_FROM[player], "patchA": None, "shrinkA": 0, "shrinkB": sqrt(node["receipts"] * DOT_AREA) / 2 + 1}
            if player in LEADER_FROM
            else None
        )
        label = ax.annotate(
            f"{player} {int(node['receipts'])}", (node["mean_x"], node["mean_y"]), xytext=(right, up), textcoords="offset points", fontsize=SMALL,
            fontweight=MEDIUM, color=ENGLAND, ha=align, va="center", zorder=7,
            bbox={"boxstyle": "square,pad=0.02", "facecolor": BACKGROUND, "edgecolor": "none", "alpha": 0.8}, arrowprops=leader,
        )
        leave_uncounted(label)
    attack_arrow(ax, 22, 76, 22)


def draw_facts(figure: Figure, facts: pd.DataFrame, peers: pd.DataFrame) -> None:
    heading(figure, LIST_X, 0.625, "One fact per player", LESS_CERTAIN)
    for x, name in ((TYPICAL_X, "median"), (PAGE_RIGHT, "rank")):
        figure.text(x, 0.598, name, fontsize=SMALL, color=SECONDARY, ha="right", va="center")
    y = LIST_TOP
    for passes, title, colour, weight in ((True, "Pass a chance test", ENGLAND, SEMIBOLD), (False, "Could be chance", SECONDARY, MEDIUM)):
        figure.text(LIST_X, y, title, fontsize=SMALL, color=SECONDARY, va="center")
        figure.add_artist(Line2D((LIST_X, PAGE_RIGHT), (y - 0.016, y - 0.016), color=LINE, linewidth=0.8))
        y -= GROUP_STEP
        for _, fact in facts[facts["passes"] == passes].sort_values("p_any").iterrows():
            strip_values(fact, peers)
            figure.text(LIST_X, y, fact["player"], fontsize=BODY_SIZE, fontweight=weight, color=colour, va="center")
            figure.text(FACT_X, y, FACT_TEXTS[fact["player"], fact["metric"]], fontsize=SMALL, va="center")
            figure.text(VALUE_X, y, shown(fact["value"], fact["metric"]), fontsize=BODY_SIZE + 1, fontweight=weight, color=colour, ha="right", va="center")
            figure.text(TYPICAL_X, y, shown(fact["peer_median"], fact["metric"]), fontsize=SMALL, color=SECONDARY, ha="right", va="center")
            figure.text(PAGE_RIGHT, y, f"{int(fact['rank'])}/{int(fact['of'])}", fontsize=SMALL, color=SECONDARY, ha="right", va="center")
            y -= ROW_STEP
        y -= 0.01


def check_claims(eleven: pd.DataFrame, nodes: pd.DataFrame, facts: pd.DataFrame) -> None:
    if set(facts["player"]) != set(eleven["player"]):
        raise ValueError("The facts are not about the eleven of the pitch")
    if set(eleven.nlargest(3, "receipts")["player"]) != set(MOST_RECEIPTS) or eleven.nsmallest(1, "receipts")["player"].item() != FEWEST:
        raise ValueError("The title no longer says who receives most and least")
    if set(nodes.nlargest(2, "between_lines")["player"]) != set(MOST_BETWEEN):
        raise ValueError("Foden and Bellingham no longer receive most between the lines")


def check_partners(pairs: pd.DataFrame) -> None:
    first = pairs[pairs["order"] == 1].set_index("passer")["recipient"]
    if first["Stones"] != "Walker" or first["Walker"] != "Stones":
        raise ValueError("Stones and Walker are no longer the main target of each other")


def build() -> Figure:
    nodes, pairs, facts, peers = (read(f"v3_p07_{name}") for name in ("nodes", "pairs", "one_fact", "one_fact_peers"))
    between = single(read("v4_p07_between_lines_summary"), metric="between_lines_receipt_share")
    teams = read("v4_p07_between_lines_teams").set_index("team")["value"]
    if england_rank(teams) != between["rank"]:
        raise ValueError("Between the lines: the team table and the summary disagree")
    eleven = nodes[nodes["eleven"]]
    check_claims(eleven, nodes, facts)
    check_partners(pairs)
    figure = create_page(
        "Stones, Walker and Rice see the ball most; Kane least",
        "How the ball moves between players",
        (
            "7 matches, normal time, open play. Between lines: 2+ rivals ahead, 2+ behind; midfield to box only.",
            f"Players' median: same position, {facts['min_minutes'].iloc[0]:.0f}+ minutes. Less certain: few matches; facts picked from {facts['measures'].iloc[0]} measures.",
        ),
        7,
    )
    draw_figures(figure, eleven, between)
    draw_network(figure, eleven, pairs)
    draw_facts(figure, facts, peers)
    return figure


def main() -> None:
    publish(build, 7)


if __name__ == "__main__":
    main()
