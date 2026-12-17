# Experiment D (H3): which features transfer

Each row adds one group to the row above: satellite -> + meteorology -> + calendar -> + static. gain_r2: R2 gained by that step.

| split | features | r2 | r2_std | rmse | gain_r2 |
|---|---|---|---|---|---|
| random | s5p_met_cal | 0.364 | 0.001 | 8.915 |  |
| random | full | 0.714 | 0.002 | 5.984 | 0.349 |
| random_station | s5p_met_cal | 0.348 | 0.027 | 9.016 |  |
| random_station | full | 0.411 | 0.023 | 8.569 | 0.063 |
| spatial_block | s5p_met_cal | 0.280 | 0.082 | 9.266 |  |
| spatial_block | full | 0.334 | 0.100 | 8.886 | 0.054 |
| leave_country | s5p_met_cal | 0.310 | 0.096 | 8.999 |  |
| leave_country | full | 0.353 | 0.110 | 8.698 | 0.042 |

## H3 head to head: meteorology vs static features, each added to s5p

(no runs yet)
