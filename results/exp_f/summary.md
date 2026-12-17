# Experiment F: local context

Does information about the station's immediate surroundings reduce the transfer error? d_r2, d_rmse: change against the full model in the same split.

| split | features | r2 | r2_std | rmse | bias | d_r2 | d_rmse | skipped |
|---|---|---|---|---|---|---|---|---|
| random | full | 0.714 | 0.002 | 5.984 | -0.002 | 0.000 | 0.000 | - |
| random | full + local 100/300 m | 0.731 | 0.001 | 5.801 | -0.001 | 0.017 | -0.183 | - |
| random | full + station type (upper bound) | 0.732 | 0.002 | 5.788 | -0.001 | 0.018 | -0.196 | - |
| random_station | full | 0.411 | 0.023 | 8.569 | 0.157 | 0.000 | 0.000 | - |
| random_station | full + local 100/300 m | 0.429 | 0.034 | 8.430 | 0.232 | 0.018 | -0.139 | - |
| random_station | full + station type (upper bound) | 0.542 | 0.022 | 7.550 | 0.112 | 0.131 | -1.019 | - |
| spatial_block | full | 0.334 | 0.100 | 8.886 | 0.275 | 0.000 | 0.000 | - |
| spatial_block | full + local 100/300 m | 0.373 | 0.086 | 8.635 | 0.240 | 0.039 | -0.251 | - |
| spatial_block | full + station type (upper bound) | 0.472 | 0.068 | 7.947 | 0.219 | 0.138 | -0.940 | - |
| leave_country | full | 0.353 | 0.110 | 8.698 | 0.348 | 0.000 | 0.000 | - |
| leave_country | full + local 100/300 m | 0.392 | 0.116 | 8.425 | 0.310 | 0.039 | -0.273 | - |
| leave_country | full + station type (upper bound) | 0.511 | 0.081 | 7.545 | 0.164 | 0.159 | -1.154 | - |

## Bias and R2 by station type, spatial_block

| station_type | full: bias | full: r2 | full + local 100/300 m: bias | full + local 100/300 m: r2 | full + station type (upper bound): bias | full + station type (upper bound): r2 |
|---|---|---|---|---|---|---|
| background | 2.571 | 0.270 | 2.374 | 0.321 | 0.172 | 0.509 |
| industrial | 0.388 | 0.265 | 0.447 | 0.272 | -0.232 | 0.296 |
| traffic | -4.833 | 0.138 | -4.543 | 0.182 | 0.513 | 0.254 |

## Bias and R2 by station type, leave_country

| station_type | full: bias | full: r2 | full + local 100/300 m: bias | full + local 100/300 m: r2 | full + station type (upper bound): bias | full + station type (upper bound): r2 |
|---|---|---|---|---|---|---|
| background | 2.644 | 0.261 | 2.492 | 0.287 | 0.162 | 0.524 |
| industrial | 0.473 | 0.244 | 0.468 | 0.278 | -0.033 | 0.311 |
| traffic | -4.615 | 0.108 | -4.397 | 0.148 | 0.674 | 0.250 |
