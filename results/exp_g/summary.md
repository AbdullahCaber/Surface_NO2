# Experiment G: overpass-time target vs 24-hour mean

Same model and splits; only the target changes. The 24-hour mean needs 18 valid hours, so the rows differ slightly.

| split | features | r2 | r2_std | rmse | bias |
|---|---|---|---|---|---|
| random | overpass 11-14 UTC (H1) | 0.714 | 0.002 | 5.984 | -0.002 |
| random | 24-hour mean | 0.761 | 0.001 | 5.855 | -0.002 |
| random_station | overpass 11-14 UTC (H1) | 0.411 | 0.023 | 8.569 | 0.157 |
| random_station | 24-hour mean | 0.556 | 0.030 | 7.958 | 0.027 |
| spatial_block | overpass 11-14 UTC (H1) | 0.334 | 0.100 | 8.886 | 0.275 |
| spatial_block | 24-hour mean | 0.485 | 0.043 | 8.377 | 0.094 |
| leave_country | overpass 11-14 UTC (H1) | 0.353 | 0.110 | 8.698 | 0.348 |
| leave_country | 24-hour mean | 0.505 | 0.082 | 8.196 | -0.071 |
| temporal | overpass 11-14 UTC (H1) | 0.651 |  | 6.129 | 0.890 |
| temporal | 24-hour mean | 0.713 |  | 6.042 | 1.025 |
