from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

from build_up import PROCESSED_DIR
from labels_inputs import NEW_FINDINGS, REPORT_FINDINGS, Ceiling, Finding, evidence_for

OUTPUT_FILE = PROCESSED_DIR / "report_labels.csv"
SOLID = "SOLID"
LEAD = "LEAD"
NONE = "none"
CASE = "case"
TOLERANCE = 1e-12
QUARTILES = (0.25, 0.5, 0.75)


@dataclass(frozen=True)
class Label:
    label: str
    ceiling: Ceiling | None = None
    label_without_ceiling: str | None = None
    value: float | None = None
    value_elsewhere: float | None = None
    judged_value: float | None = None
    q1: float | None = None
    median: float | None = None
    q3: float | None = None
    leave_one_out_low: float | None = None
    leave_one_out_high: float | None = None
    n: float | None = None
    n_min: float | None = None
    matches_same_side: int | None = None
    matches_with_cases: int | None = None
    gate_1_different: bool | None = None
    gate_2_any_match_removed: bool | None = None
    gate_3_enough_cases: bool | None = None


def _ratio(top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    top, bottom = np.asarray(top, dtype=float), np.asarray(bottom, dtype=float)
    return np.divide(top, bottom, out=np.full(np.broadcast(top, bottom).shape, np.nan), where=bottom > 0)


def _side_of_band(values: np.ndarray, low: float, high: float) -> np.ndarray:
    return np.where(values < low - TOLERANCE, -1, np.where(values > high + TOLERANCE, 1, 0))


def _side_of_zero(values: np.ndarray) -> np.ndarray:
    return np.where(np.abs(values) < TOLERANCE, 0, np.sign(values))


def _pooled_by_unit(rows: pd.DataFrame) -> pd.DataFrame:
    sums = rows[rows["n"] > 0].groupby("unit")[["total", "n"]].sum()
    return sums.assign(rate=sums["total"] / sums["n"])


def _minimum_cases(others: pd.DataFrame) -> float:
    rows, units = others[others["n"] > 0], _pooled_by_unit(others)
    freedom = len(rows) - len(units)
    if freedom < 1 or len(units) < 3:
        return np.nan
    residual = rows["total"] / rows["n"] - rows["unit"].map(units["rate"])
    within = float((rows["n"] * residual**2).sum() / freedom)
    cases = float(units["n"].sum())
    mean = float(units["total"].sum() / cases)
    spread = float((units["n"] * (units["rate"] - mean) ** 2).sum())
    between = (spread - (len(units) - 1) * within) / (cases - float((units["n"] ** 2).sum()) / cases)
    return within / between if between > 0 else np.inf


def _gap(faced: np.ndarray, elsewhere: np.ndarray) -> np.ndarray:
    return _ratio(faced[..., 0], faced[..., 1]) - _ratio(elsewhere[..., 0], elsewhere[..., 1])


def _band_of_gaps(elsewhere: pd.DataFrame, units: list[str]) -> list[float]:
    blocks = []
    for unit in units:
        rows = elsewhere.loc[elsewhere["unit"] == unit, ["total", "n"]].to_numpy(float)
        blocks.append([np.stack([row, rows.sum(axis=0) - row]) for row in rows])
    sums = np.array([np.sum(choice, axis=0) for choice in product(*blocks)])
    gaps = _gap(sums[:, 0], sums[:, 1])
    return [float(np.quantile(gaps[~np.isnan(gaps)], q)) for q in QUARTILES]


def _without_each(rows: np.ndarray) -> np.ndarray:
    return rows.sum(axis=0) - rows


def _capped(label: str, ceiling: Ceiling | None) -> str:
    return LEAD if label == SOLID and ceiling is not None else label


def label_metric(
    matches: pd.DataFrame | None,
    others: pd.DataFrame | None,
    elsewhere: pd.DataFrame | None = None,
    ceiling: Ceiling | None = None,
) -> Label:
    if ceiling == "count":
        return Label(CASE, ceiling)
    if ceiling == "no_reference":
        return Label(LEAD, ceiling)
    if matches is None or others is None:
        raise ValueError("A metric without matches or reference needs the ceiling 'count' or 'no_reference'")
    own = matches[["total", "n"]].to_numpy(float)
    value, cases = float(_ratio(*own.sum(axis=0))), float(own[:, 1].sum())
    if elsewhere is None:
        q1, median, q3 = (float(np.quantile(_pooled_by_unit(others)["rate"], q)) for q in QUARTILES)
        judged, value_elsewhere = value, None
        kept = _without_each(own)
        without = _ratio(kept[:, 0], kept[:, 1])
        same = _side_of_zero(_ratio(own[:, 0], own[:, 1]) - median) == _side_of_zero(judged - median)
    else:
        units = matches["unit"].tolist()
        q1, median, q3 = _band_of_gaps(elsewhere, units)
        other = elsewhere.groupby("unit")[["total", "n"]].sum().loc[units].to_numpy(float)
        judged, value_elsewhere = float(_gap(own.sum(axis=0), other.sum(axis=0))), float(_ratio(*other.sum(axis=0)))
        without = _gap(_without_each(own), _without_each(other))
        same = _side_of_zero(_gap(own, other)) == _side_of_zero(judged)
    side = int(_side_of_band(judged, q1, q3))
    n_min = _minimum_cases(others)
    different = side != 0
    survives = different and bool((_side_of_band(without, q1, q3) == side).all())
    enough = bool(cases >= n_min)
    raw = NONE if not different else SOLID if survives and enough else LEAD
    return Label(
        label=_capped(raw, ceiling),
        ceiling=ceiling,
        label_without_ceiling=raw,
        value=value,
        value_elsewhere=value_elsewhere,
        judged_value=judged,
        q1=q1,
        median=median,
        q3=q3,
        leave_one_out_low=float(np.nanmin(without)),
        leave_one_out_high=float(np.nanmax(without)),
        n=cases,
        n_min=n_min,
        matches_same_side=int(same.sum()),
        matches_with_cases=int((own[:, 1] > 0).sum()),
        gate_1_different=different,
        gate_2_any_match_removed=survives,
        gate_3_enough_cases=enough,
    )


def _row(finding: Finding) -> dict:
    evidence = evidence_for(finding)
    tables = (None, None, None) if evidence is None else (evidence.matches, evidence.others, evidence.elsewhere)
    described = {"metric": finding.metric, "finding": finding.name, "kind": finding.kind}
    return described | vars(label_metric(*tables, finding.ceiling))


def export() -> pd.DataFrame:
    table = pd.DataFrame([_row(finding) for finding in (*REPORT_FINDINGS, *NEW_FINDINGS)])
    if table["metric"].duplicated().any():
        raise ValueError("Repeated metric identifiers")
    table.to_csv(OUTPUT_FILE, index=False)
    return table


if __name__ == "__main__":
    labels = export()
    print(labels.groupby(["label", "ceiling"], dropna=False).size().to_string())
