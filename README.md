# England pre-match report, UEFA Euro 2024

A 10-page pre-match report on England, built from StatsBomb open data (event and 360) with one command.

## Run it

You need [uv](https://docs.astral.sh/uv/) and Python 3.13 or newer (uv installs Python if it is missing). From this folder:

```bash
uv run python src/run_all.py
```

`uv run` installs the locked dependencies. The first run downloads the raw data (about 560 MB) into `data/raw/`; later runs reuse it. The download takes about 3 minutes and prints nothing until it ends. The rest takes about 6 minutes on an Apple silicon Mac and uses up to about 2.6 GB of memory. It stops at the first step that fails and prints the error.

## What comes out

The PDF and the summary tables are already in this folder; a run writes them again and adds the rest, including the event-level tables.

| Path | Content |
|---|---|
| `output/report/england_prematch_report.pdf` | The report |
| `output/report/preview_v4/` | One PNG per page |
| `data/processed/` | The tables behind the report ([guide](data/processed/README.md)) |
| `output/checks/` | Five check charts, not part of the report |

## Where each page comes from

`src/run_all.py` lists the steps in order. Page NN is drawn by `src/report_v4_page_NN.py` from the tables that these modules write:

| Page | Topic | Data modules in `src/` |
|---|---|---|
| 1 | Summary | `v3_p01_summary`, `v3_p03_profile`, `v3_p04_build_up`, `v3_p10_set_pieces`, `lanes_profile` |
| 2 | Line-ups and shapes | `lineup`, `v3_p02_shapes` |
| 3 | Style | `v3_p03_profile` |
| 4 | Build-up and ball wins | `goalkeeper`, `v3_p04_build_up`, `v3_p04_after_regain` |
| 5 | Attacking lanes | `lanes_profile` |
| 6 | Shots | `v3_p06_shots`, `v4_p06_creators` |
| 7 | Players | `v3_p07_players`, `v3_p07_one_fact`, `v4_p07_between_lines` |
| 8 | Defending | `v3_p08_pressing`, `v3_p08_shape` |
| 9 | Opponents' arrivals and shots | `v3_p09_opponent_arrivals`, `lanes_profile` |
| 10 | Set pieces | `v3_p10_set_pieces`, `goalkeeper` |

`labels` holds the rule behind the "less certain" note. The other modules are shared calculations and drawing helpers.

## How to read the numbers

- **Definitions**: in the `*_definitions.csv` files of `data/processed/` and in the code.
- **Median** on the pages: the median of the other 23 teams or, for players, of their players in the same position. Matches against England are left out. "Usual" on page 9 is the same opponents in their other matches.
- **Pitch**: England attack from left to right, with their left at the top. Rivals attack from right to left.
- **Scope**: normal time, unless the page says otherwise.

## Credits

- Data: **StatsBomb** open data, from [hudl/open-data](https://github.com/hudl/open-data). The logo belongs to StatsBomb and is used to credit the data.
- The download also fetches Karun Singh's public [expected threat grid](https://karun.in/blog/data/open_xt_12x8_v1.json), a fixed table of zone values. It is used for five of the 89 measures screened for the player facts on page 7 and for some columns in `data/processed/`. No page prints an expected threat number.
- Where StatsBomb publishes no definition, the thresholds are public ones from other providers, used as rules and not as data. The ones behind numbers printed on the pages: Wyscout's long pass (a high pass over 25 m or a ground pass over 45 m; Pickford's passes on page 4 and the short build-ups on pages 3 and 8), Opta's long pass (32 m or more; page 7) and Opta's high zone (within 40 m of the goal; page 4). Wyscout's progressive-pass distances are also used, in measures that no page prints.
- Font: Mukta Mahee (SIL Open Font License), shipped in `assets/fonts/`.
