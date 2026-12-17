# Experiment A: errors by station type
nRMSE = RMSE / mean observation; rel_bias = bias / mean observation.
## By station type
| split | station_type | n_stations | mean_obs | rmse | nrmse | bias | rel_bias | r2 |
|---|---|---|---|---|---|---|---|---|
| random | background | 1408 | 8.051 | 4.739 | 0.589 | 0.810 | 0.101 | 0.651 |
| random | industrial | 375 | 8.892 | 5.975 | 0.672 | -0.095 | -0.011 | 0.550 |
| random | traffic | 630 | 19.5 | 8.047 | 0.412 | -1.700 | -0.087 | 0.660 |
| random_station | background | 1408 | 8.051 | 6.541 | 0.812 | 2.452 | 0.305 | 0.334 |
| random_station | industrial | 375 | 8.892 | 7.420 | 0.834 | 0.312 | 0.035 | 0.306 |
| random_station | traffic | 630 | 19.5 | 12.3 | 0.632 | -4.904 | -0.251 | 0.201 |
| spatial_block | background | 1408 | 8.051 | 6.853 | 0.851 | 2.571 | 0.319 | 0.270 |
| spatial_block | industrial | 375 | 8.892 | 7.637 | 0.859 | 0.388 | 0.044 | 0.265 |
| spatial_block | traffic | 630 | 19.5 | 12.8 | 0.657 | -4.833 | -0.248 | 0.138 |
| leave_country | background | 1408 | 8.051 | 6.892 | 0.856 | 2.644 | 0.328 | 0.261 |
| leave_country | industrial | 375 | 8.892 | 7.749 | 0.871 | 0.473 | 0.053 | 0.244 |
| leave_country | traffic | 630 | 19.5 | 13.0 | 0.668 | -4.615 | -0.236 | 0.108 |
| temporal | background | 1300 | 7.667 | 5.000 | 0.652 | 1.425 | 0.186 | 0.535 |
| temporal | industrial | 328 | 8.663 | 6.154 | 0.710 | 0.114 | 0.013 | 0.507 |
| temporal | traffic | 594 | 18.3 | 8.015 | 0.439 | 0.195 | 0.011 | 0.602 |

## By station area
| split | station_area | n_stations | mean_obs | rmse | nrmse | bias | rel_bias | r2 |
|---|---|---|---|---|---|---|---|---|
| random | rural | 419 | 4.975 | 3.540 | 0.712 | 0.182 | 0.037 | 0.577 |
| random | suburban | 611 | 8.629 | 5.183 | 0.601 | 0.278 | 0.032 | 0.620 |
| random | urban | 1383 | 14.2 | 6.829 | 0.480 | -0.183 | -0.013 | 0.698 |
| random_station | rural | 419 | 4.975 | 3.960 | 0.796 | 0.492 | 0.099 | 0.471 |
| random_station | suburban | 611 | 8.629 | 6.685 | 0.775 | 0.855 | 0.099 | 0.368 |
| random_station | urban | 1383 | 14.2 | 10.2 | 0.717 | -0.261 | -0.018 | 0.326 |
| spatial_block | rural | 419 | 4.975 | 4.084 | 0.821 | 0.564 | 0.113 | 0.437 |
| spatial_block | suburban | 611 | 8.629 | 7.032 | 0.815 | 1.143 | 0.132 | 0.301 |
| spatial_block | urban | 1383 | 14.2 | 10.6 | 0.745 | -0.241 | -0.017 | 0.273 |
| leave_country | rural | 419 | 4.975 | 4.215 | 0.847 | 0.688 | 0.138 | 0.400 |
| leave_country | suburban | 611 | 8.629 | 7.113 | 0.824 | 1.099 | 0.127 | 0.284 |
| leave_country | urban | 1383 | 14.2 | 10.7 | 0.754 | -0.058 | -0.004 | 0.255 |
| temporal | rural | 391 | 4.954 | 3.663 | 0.739 | 0.340 | 0.069 | 0.526 |
| temporal | suburban | 551 | 8.301 | 5.280 | 0.636 | 0.698 | 0.084 | 0.548 |
| temporal | urban | 1280 | 13.4 | 6.991 | 0.522 | 1.134 | 0.085 | 0.629 |

## Type effect with location held fixed
OLS of station nRMSE on type, area, country and log distance to the nearest training station; coefficients against a background, rural station.

| split | term | coef | se | n_stations | r2 |
|---|---|---|---|---|---|
| random | station_type=industrial | -0.010 | 0.016 | 2409 | 0.205 |
| random | station_type=traffic | -0.160 | 0.009 | 2409 | 0.205 |
| random | station_area=suburban | -0.150 | 0.024 | 2409 | 0.205 |
| random | station_area=urban | -0.193 | 0.024 | 2409 | 0.205 |
| random_station | station_type=industrial | -0.062 | 0.026 | 2409 | 0.112 |
| random_station | station_type=traffic | -0.273 | 0.019 | 2409 | 0.112 |
| random_station | station_area=suburban | -0.117 | 0.040 | 2409 | 0.112 |
| random_station | station_area=urban | -0.063 | 0.042 | 2409 | 0.112 |
| random_station | log1p(dist_train_km) | 0.025 | 0.013 | 2409 | 0.112 |
| spatial_block | station_type=industrial | -0.106 | 0.028 | 2409 | 0.115 |
| spatial_block | station_type=traffic | -0.284 | 0.018 | 2409 | 0.115 |
| spatial_block | station_area=suburban | -0.165 | 0.045 | 2409 | 0.115 |
| spatial_block | station_area=urban | -0.127 | 0.047 | 2409 | 0.115 |
| spatial_block | log1p(dist_train_km) | 0.133 | 0.044 | 2409 | 0.115 |
| leave_country | station_type=industrial | -0.125 | 0.031 | 2409 | 0.141 |
| leave_country | station_type=traffic | -0.272 | 0.019 | 2409 | 0.141 |
| leave_country | station_area=suburban | -0.146 | 0.041 | 2409 | 0.141 |
| leave_country | station_area=urban | -0.119 | 0.041 | 2409 | 0.141 |
| leave_country | log1p(dist_train_km) | 0.056 | 0.014 | 2409 | 0.141 |
| temporal | station_type=industrial | -0.029 | 0.023 | 2202 | 0.169 |
| temporal | station_type=traffic | -0.202 | 0.013 | 2202 | 0.169 |
| temporal | station_area=suburban | -0.126 | 0.026 | 2202 | 0.169 |
| temporal | station_area=urban | -0.142 | 0.026 | 2202 | 0.169 |
| temporal | log1p(dist_train_km) | 0.043 | 0.019 | 2202 | 0.169 |
