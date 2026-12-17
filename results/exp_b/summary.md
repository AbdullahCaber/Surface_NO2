# Experiment B: location (static) features

d_r2, d_rmse: change against the full model in the same split.

| split | features | r2 | r2_std | rmse | bias | d_r2 | d_rmse |
|---|---|---|---|---|---|---|---|
| random | full | 0.714 | 0.002 | 5.984 | -0.002 | 0.000 | 0.000 |
| random | no_static | 0.364 | 0.001 | 8.915 | 0.000 | -0.349 | 2.931 |
| random_station | full | 0.411 | 0.023 | 8.569 | 0.157 | 0.000 | 0.000 |
| random_station | no_static | 0.348 | 0.027 | 9.016 | -0.023 | -0.063 | 0.447 |
| spatial_block | full | 0.334 | 0.100 | 8.886 | 0.275 | 0.000 | 0.000 |
| spatial_block | no_static | 0.280 | 0.082 | 9.266 | 0.094 | -0.054 | 0.380 |
| leave_country | full | 0.353 | 0.110 | 8.698 | 0.348 | 0.000 | 0.000 |
| leave_country | no_static | 0.310 | 0.096 | 8.999 | 0.290 | -0.042 | 0.300 |

## R2 by station type, random

| station_type | full | no_static |
|---|---|---|
| background | 0.651 | 0.379 |
| industrial | 0.550 | 0.330 |
| traffic | 0.660 | 0.049 |

## R2 by station type, spatial_block

| station_type | full | no_static |
|---|---|---|
| background | 0.270 | 0.298 |
| industrial | 0.265 | 0.237 |
| traffic | 0.138 | -0.018 |
