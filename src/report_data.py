import pandas as pd

from build_up import PROCESSED_DIR
from england_positions import TEAM

LABELS_FILE = PROCESSED_DIR / "report_labels.csv"
SOLID, LEAD, NO_LABEL = "SOLID", "LEAD", "none"
LABELS = (SOLID, LEAD, NO_LABEL)
CATALOGUE_TOLERANCE = 1e-9


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / f"{name}.csv")


def single(table: pd.DataFrame, **filters: object) -> pd.Series:
    for column, value in filters.items():
        table = table[table[column] == value]
    if len(table) != 1:
        raise ValueError(f"Expected one row for {filters}, found {len(table)}")
    return table.iloc[0]


def label_row(metric: str) -> pd.Series:
    labels = pd.read_csv(LABELS_FILE, keep_default_na=False, na_values=[""])
    rows = labels[labels["metric"] == metric]
    if len(rows) != 1:
        raise ValueError(f"{LABELS_FILE.name}: {len(rows)} rows for metric {metric!r}, expected 1")
    row = rows.iloc[0]
    if row["label"] not in LABELS:
        raise ValueError(f"{LABELS_FILE.name}: unknown label {row['label']!r} for metric {metric!r}")
    return row


def label_of(metric: str) -> str:
    return str(label_row(metric)["label"])


def check_against_catalogue(rows: dict[str, pd.Series]) -> None:
    for metric, row in rows.items():
        catalogue = label_row(metric)
        for name in ("value", "n", "median"):
            if abs(row[name] - catalogue[name]) > CATALOGUE_TOLERANCE:
                raise ValueError(f"{metric}: {name} is {row[name]}, the label catalogue has {catalogue[name]}")


def england_rank(teams: pd.Series) -> int:
    return int((teams > teams[TEAM]).sum()) + 1


def ordinal(number: int) -> str:
    suffix = "th" if 10 <= number % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
    return f"{number}{suffix}"
