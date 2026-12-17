# Experiment B: location (static) features

d_r2, d_rmse: change against the full model in the same split.

| split | features | r2 | r2_std | rmse | bias | d_r2 | d_rmse |
|---|---|---|---|---|---|---|---|
| random | full | 0.714 | 0.002 | 5.984 | -0.002 | 0.000 | 0.000 |
| random | no_static | 0.364 | 0.001 | 8.915 | 0.000 | -0.349 | 2.931 |
| random | no_built | 0.679 | 0.002 | 6.332 | -0.001 | -0.034 | 0.348 |
| random | no_tree | 0.697 | 0.003 | 6.152 | -0.002 | -0.016 | 0.167 |
| random | no_ndvi | 0.704 | 0.002 | 6.084 | -0.002 | -0.010 | 0.100 |
| random | no_elevation | 0.701 | 0.002 | 6.112 | -0.001 | -0.012 | 0.128 |
| random_station | full | 0.411 | 0.023 | 8.569 | 0.157 | 0.000 | 0.000 |
| random_station | no_static | 0.348 | 0.027 | 9.016 | -0.023 | -0.063 | 0.447 |
| random_station | no_built | 0.355 | 0.021 | 8.968 | 0.145 | -0.056 | 0.399 |
| random_station | no_tree | 0.404 | 0.035 | 8.621 | 0.096 | -0.007 | 0.052 |
| random_station | no_ndvi | 0.392 | 0.026 | 8.703 | 0.096 | -0.019 | 0.134 |
| random_station | no_elevation | 0.399 | 0.026 | 8.653 | 0.119 | -0.012 | 0.084 |
| spatial_block | full | 0.334 | 0.100 | 8.886 | 0.275 | 0.000 | 0.000 |
| spatial_block | no_static | 0.280 | 0.082 | 9.266 | 0.094 | -0.054 | 0.380 |
| spatial_block | no_built | 0.289 | 0.096 | 9.201 | 0.107 | -0.045 | 0.315 |
| spatial_block | no_tree | 0.319 | 0.083 | 9.006 | 0.319 | -0.015 | 0.120 |
| spatial_block | no_ndvi | 0.324 | 0.098 | 8.959 | 0.156 | -0.010 | 0.073 |
| spatial_block | no_elevation | 0.315 | 0.100 | 9.026 | 0.316 | -0.020 | 0.140 |
| leave_country | full | 0.353 | 0.110 | 8.698 | 0.348 | 0.000 | 0.000 |
| leave_country | no_static | 0.310 | 0.096 | 8.999 | 0.290 | -0.042 | 0.300 |
| leave_country | no_built | 0.330 | 0.147 | 8.822 | -0.040 | -0.023 | 0.124 |
| leave_country | no_tree | 0.324 | 0.097 | 8.899 | 0.446 | -0.029 | 0.200 |
| leave_country | no_ndvi | 0.339 | 0.092 | 8.797 | 0.342 | -0.013 | 0.099 |
| leave_country | no_elevation | 0.350 | 0.129 | 8.699 | 0.315 | -0.002 | 0.001 |

## R2 by station type, random

| station_type | full | no_static | no_built | no_tree | no_ndvi | no_elevation |
|---|---|---|---|---|---|---|
| background | 0.651 | 0.379 | 0.619 | 0.634 | 0.640 | 0.636 |
| industrial | 0.550 | 0.330 | 0.525 | 0.541 | 0.538 | 0.540 |
| traffic | 0.660 | 0.049 | 0.605 | 0.635 | 0.647 | 0.643 |

## R2 by station type, spatial_block

| station_type | full | no_static | no_built | no_tree | no_ndvi | no_elevation |
|---|---|---|---|---|---|---|
| background | 0.270 | 0.298 | 0.250 | 0.245 | 0.275 | 0.223 |
| industrial | 0.265 | 0.237 | 0.173 | 0.270 | 0.269 | 0.278 |
| traffic | 0.138 | -0.018 | 0.053 | 0.105 | 0.107 | 0.111 |
