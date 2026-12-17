# Experiment D (H3): which features transfer

Each row adds one group to the row above: satellite -> + meteorology -> + calendar -> + static. gain_r2: R2 gained by that step.

| split | features | r2 | r2_std | rmse | gain_r2 |
|---|---|---|---|---|---|
| random | s5p | 0.268 | 0.001 | 9.565 |  |
| random | s5p_met | 0.351 | 0.001 | 9.010 | 0.082 |
| random | s5p_met_cal | 0.364 | 0.001 | 8.915 | 0.014 |
| random | full | 0.714 | 0.002 | 5.984 | 0.349 |
| random_station | s5p | 0.269 | 0.024 | 9.546 |  |
| random_station | s5p_met | 0.335 | 0.027 | 9.107 | 0.066 |
| random_station | s5p_met_cal | 0.348 | 0.027 | 9.016 | 0.013 |
| random_station | full | 0.411 | 0.023 | 8.569 | 0.063 |
| spatial_block | s5p | 0.238 | 0.073 | 9.542 |  |
| spatial_block | s5p_met | 0.268 | 0.083 | 9.346 | 0.030 |
| spatial_block | s5p_met_cal | 0.280 | 0.082 | 9.266 | 0.012 |
| spatial_block | full | 0.334 | 0.100 | 8.886 | 0.054 |
| leave_country | s5p | 0.221 | 0.059 | 9.569 |  |
| leave_country | s5p_met | 0.297 | 0.092 | 9.087 | 0.076 |
| leave_country | s5p_met_cal | 0.310 | 0.096 | 8.999 | 0.013 |
| leave_country | full | 0.353 | 0.110 | 8.698 | 0.042 |

## H3 head to head: meteorology vs static features, each added to s5p

| split | features | r2 | r2_std | rmse | bias |
|---|---|---|---|---|---|
| random | s5p | 0.268 | 0.001 | 9.565 | -0.000 |
| random | s5p + meteorology | 0.351 | 0.001 | 9.010 | 0.001 |
| random | s5p + static (S2 NDVI, land cover, DEM) | 0.633 | 0.002 | 6.771 | -0.001 |
| random | linear, s5p only (proposal baseline) | 0.263 | 0.001 | 9.596 | 0.000 |
| random_station | s5p | 0.269 | 0.024 | 9.546 | -0.001 |
| random_station | s5p + meteorology | 0.335 | 0.027 | 9.107 | -0.021 |
| random_station | s5p + static (S2 NDVI, land cover, DEM) | 0.319 | 0.027 | 9.210 | 0.268 |
| random_station | linear, s5p only (proposal baseline) | 0.264 | 0.023 | 9.576 | 0.000 |
| spatial_block | s5p | 0.238 | 0.073 | 9.542 | 0.176 |
| spatial_block | s5p + meteorology | 0.268 | 0.083 | 9.346 | 0.103 |
| spatial_block | s5p + static (S2 NDVI, land cover, DEM) | 0.247 | 0.090 | 9.469 | 0.569 |
| spatial_block | linear, s5p only (proposal baseline) | 0.235 | 0.076 | 9.555 | 0.175 |
| leave_country | s5p | 0.221 | 0.059 | 9.569 | 0.992 |
| leave_country | s5p + meteorology | 0.297 | 0.092 | 9.087 | 0.390 |
| leave_country | s5p + static (S2 NDVI, land cover, DEM) | 0.213 | 0.156 | 9.569 | 1.016 |
| leave_country | linear, s5p only (proposal baseline) | 0.223 | 0.059 | 9.561 | 0.874 |
