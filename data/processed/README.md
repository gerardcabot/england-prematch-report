# data/processed

Tables written by `src/run_all.py`. Do not edit them by hand: each run writes them again.

## Conventions

- `x` runs from 0 to 120 and `y` from 0 to 80, as in StatsBomb. Unless a definitions file says otherwise, the team of the row attacks towards x = 120 and y = 0 is its left.
- StatsBomb gives no unit for `x` and `y`. We read them as yards.
- `value` is usually `total` / `n`; `median`, `q1` and `q3` describe the other teams or their players in the same position; rank 1 is the highest value.
- The comparisons in the `v3_*`, `v4_*`, `lanes_profile_*`, `players_defending_*`, `press_beaten_summary`, `report_labels` and `goalkeeper_summary` tables leave out matches against England; the other tables count every match. Two parts differ, and no page prints them: in the player rows of `report_labels`, minutes and position group come from all matches; the `second_ball` rows of `goalkeeper_summary` count every match.
- `label` in `report_labels.csv`: `LEAD` is shown as "less certain" on the pages (the goalkeeper figures on page 4 and page 6 also mark `none`), `SOLID` passes every check, `none` does not differ enough from the other teams, `case` is a plain count.

## Tables not in the repository

The tables with one row per event or per possession (passes, shots, receptions, ball wins, set-piece starts and similar) are written by the run and are not included in the repository, because the StatsBomb user agreement does not allow passing the data on. The summaries, the team and player tables and every `*_definitions.csv` are included. Written by the run only:

- `attacking_transition_recoveries.csv`
- `central_circulation_360_passes.csv`
- `central_circulation_360_receipts.csv`
- `central_circulation_360_sanity_players.csv`
- `corner_cases_england.csv`
- `final_third_attack_england_chance_passes.csv`
- `final_third_attack_england_xt_actions.csv`
- `final_third_attack_entries.csv`
- `final_third_attack_shots.csv`
- `goalkeeper_passes.csv`
- `goalkeeper_penalties.csv`
- `goalkeeper_second_balls.csv`
- `goals_list.csv`
- `goals_sequences.csv`
- `goals_shots.csv`
- `lineup_shape_changes.csv`
- `lineup_substitutions.csv`
- `possession_style_passes.csv`
- `possession_style_possessions.csv`
- `press_beaten_possessions.csv`
- `set_piece_starts.csv`
- `timeline_changes.csv`
- `v3_p06_shots.csv`
- `v3_p07_events.csv`
- `v3_p08_pressure_locations.csv`
- `v3_p09_shots.csv`
- `v3_p10_corner_paths.csv`
- `v3_p10_free_kick_map.csv`
- `v4_p06_key_passes.csv`

## Files by group

`*_definitions.csv` explains the columns or measures of its group.

| Files | Module in `src/` | Content |
|---|---|---|
| `v3_pNN_*`, `v4_pNN_*` | `v3_pNN_*`, `v4_pNN_*` | Tables of page NN |
| `lanes_profile_*` | `lanes_profile` | Lanes of attack, pages 1, 5 and 9 |
| `report_labels` | `labels` | Team and player measures with their median and label |
| `lineup_*` | `lineup` | Line-ups, shapes, minutes and substitutions |
| `timeline_*` | `match_timeline` | Score, substitutions and shape changes over time |
| `goalkeeper_*` | `goalkeeper` | Goalkeeper passes and penalties |
| `goals_*` | `goals` | Goals and shots, for and against |
| `corner_cases_*` | `corner_delivery` | Every corner in England's matches |
| `set_piece_*` | `set_pieces` | Set-piece starts and the shots that follow |
| `press_beaten_*` | `press_beaten` | What follows when rivals press high |
| `attacking_transition_*` | `attacking_transition` | Ball wins and what follows |
| `possession_style_*` | `possession_style` | Possessions and passes |
| `central_circulation_360_*` | `central_circulation_360` | Passes and receptions between lines (360 frames) |
| `final_third_attack_*` | `final_third_attack` | Entries, crosses, shots and zone values |
| `players_minutes`, `players_peer_counts` | `players_common` | Minutes and position group of each player |
| `players_defending_*` | `players_defending` | Defensive actions by player |
