# Paired station bootstrap (B - A, 95 % interval, 1000 resamples of stations)

| claim | a | b | metric | a_value | b_value | diff | ci_low | ci_high | significant |
|---|---|---|---|---|---|---|---|---|---|
| H1: random split is optimistic | h1_random_lgbm | h1_random_station_lgbm | rmse | 5.984 | 8.588 | 2.604 | 2.374 | 2.854 | True |
| H1: random split is optimistic | h1_random_lgbm | h1_random_station_lgbm | r2 | 0.714 | 0.410 | -0.304 | -0.326 | -0.281 | True |
| H1: random split is optimistic | h1_random_lgbm | h1_spatial_block_lgbm | rmse | 5.984 | 8.936 | 2.952 | 2.715 | 3.203 | True |
| H1: random split is optimistic | h1_random_lgbm | h1_spatial_block_lgbm | r2 | 0.714 | 0.361 | -0.352 | -0.375 | -0.330 | True |
| H1: random split is optimistic | h1_random_lgbm | h1_leave_country_lgbm | rmse | 5.984 | 9.051 | 3.067 | 2.834 | 3.334 | True |
| H1: random split is optimistic | h1_random_lgbm | h1_leave_country_lgbm | r2 | 0.714 | 0.345 | -0.369 | -0.392 | -0.347 | True |
| LightGBM vs linear | h1_random_linear | h1_random_lgbm | rmse | 8.743 | 5.984 | -2.758 | -3.036 | -2.524 | True |
| LightGBM vs linear | h1_random_linear | h1_random_lgbm | r2 | 0.389 | 0.714 | 0.325 | 0.304 | 0.345 | True |
| LightGBM vs linear | h1_random_station_linear | h1_random_station_lgbm | rmse | 8.753 | 8.588 | -0.165 | -0.284 | -0.043 | True |
| LightGBM vs linear | h1_random_station_linear | h1_random_station_lgbm | r2 | 0.387 | 0.410 | 0.023 | 0.006 | 0.039 | True |
| LightGBM vs linear | h1_spatial_block_linear | h1_spatial_block_lgbm | rmse | 8.821 | 8.936 | 0.115 | -0.002 | 0.225 | False |
| LightGBM vs linear | h1_spatial_block_linear | h1_spatial_block_lgbm | r2 | 0.377 | 0.361 | -0.016 | -0.032 | 0.000 | False |
| LightGBM vs linear | h1_leave_country_linear | h1_leave_country_lgbm | rmse | 8.880 | 9.051 | 0.171 | 0.059 | 0.286 | True |
| LightGBM vs linear | h1_leave_country_linear | h1_leave_country_lgbm | r2 | 0.369 | 0.345 | -0.025 | -0.042 | -0.008 | True |
| static features (B) | abl_random_lgbm | h1_random_lgbm | rmse | 8.915 | 5.984 | -2.931 | -3.220 | -2.677 | True |
| static features (B) | abl_random_lgbm | h1_random_lgbm | r2 | 0.364 | 0.714 | 0.349 | 0.325 | 0.373 | True |
| static features (B) | abl_random_station_lgbm | h1_random_station_lgbm | rmse | 9.039 | 8.588 | -0.451 | -0.608 | -0.306 | True |
| static features (B) | abl_random_station_lgbm | h1_random_station_lgbm | r2 | 0.346 | 0.410 | 0.064 | 0.044 | 0.084 | True |
| static features (B) | abl_spatial_block_lgbm | h1_spatial_block_lgbm | rmse | 9.329 | 8.936 | -0.393 | -0.553 | -0.241 | True |
| static features (B) | abl_spatial_block_lgbm | h1_spatial_block_lgbm | r2 | 0.304 | 0.361 | 0.057 | 0.036 | 0.080 | True |
| static features (B) | abl_leave_country_lgbm | h1_leave_country_lgbm | rmse | 9.322 | 9.051 | -0.270 | -0.425 | -0.127 | True |
| static features (B) | abl_leave_country_lgbm | h1_leave_country_lgbm | r2 | 0.305 | 0.345 | 0.040 | 0.019 | 0.062 | True |
| local 100/300 m (F) | h1_random_lgbm | f_random_local | rmse | 5.984 | 5.801 | -0.183 | -0.200 | -0.166 | True |
| local 100/300 m (F) | h1_random_lgbm | f_random_local | r2 | 0.714 | 0.731 | 0.017 | 0.016 | 0.019 | True |
| local 100/300 m (F) | h1_random_station_lgbm | f_random_station_local | rmse | 8.588 | 8.449 | -0.139 | -0.235 | -0.043 | True |
| local 100/300 m (F) | h1_random_station_lgbm | f_random_station_local | r2 | 0.410 | 0.429 | 0.019 | 0.006 | 0.032 | True |
| local 100/300 m (F) | h1_spatial_block_lgbm | f_spatial_block_local | rmse | 8.936 | 8.697 | -0.239 | -0.341 | -0.138 | True |
| local 100/300 m (F) | h1_spatial_block_lgbm | f_spatial_block_local | r2 | 0.361 | 0.395 | 0.034 | 0.020 | 0.048 | True |
| local 100/300 m (F) | h1_leave_country_lgbm | f_leave_country_local | rmse | 9.051 | 8.862 | -0.190 | -0.300 | -0.087 | True |
| local 100/300 m (F) | h1_leave_country_lgbm | f_leave_country_local | r2 | 0.345 | 0.372 | 0.027 | 0.013 | 0.043 | True |
| station type, upper bound (F) | h1_random_lgbm | f_random_type | rmse | 5.984 | 5.788 | -0.196 | -0.218 | -0.173 | True |
| station type, upper bound (F) | h1_random_lgbm | f_random_type | r2 | 0.714 | 0.732 | 0.018 | 0.016 | 0.021 | True |
| station type, upper bound (F) | h1_random_station_lgbm | f_random_station_type | rmse | 8.588 | 7.565 | -1.023 | -1.152 | -0.888 | True |
| station type, upper bound (F) | h1_random_station_lgbm | f_random_station_type | r2 | 0.410 | 0.542 | 0.132 | 0.115 | 0.149 | True |
| station type, upper bound (F) | h1_spatial_block_lgbm | f_spatial_block_type | rmse | 8.936 | 8.050 | -0.886 | -1.033 | -0.743 | True |
| station type, upper bound (F) | h1_spatial_block_lgbm | f_spatial_block_type | r2 | 0.361 | 0.482 | 0.120 | 0.101 | 0.140 | True |
| station type, upper bound (F) | h1_leave_country_lgbm | f_leave_country_type | rmse | 9.051 | 8.015 | -1.037 | -1.178 | -0.898 | True |
| station type, upper bound (F) | h1_leave_country_lgbm | f_leave_country_type | r2 | 0.345 | 0.486 | 0.142 | 0.123 | 0.161 | True |
| meteorology vs static (H3) | d_random_s5p_static | d_random_s5p_met | rmse | 6.771 | 9.010 | 2.239 | 2.007 | 2.483 | True |
| meteorology vs static (H3) | d_random_s5p_static | d_random_s5p_met | r2 | 0.633 | 0.351 | -0.283 | -0.306 | -0.259 | True |
| meteorology vs static (H3) | d_random_station_s5p_static | d_random_station_s5p_met | rmse | 9.230 | 9.129 | -0.101 | -0.251 | 0.048 | False |
| meteorology vs static (H3) | d_random_station_s5p_static | d_random_station_s5p_met | r2 | 0.318 | 0.333 | 0.015 | -0.007 | 0.037 | False |
| meteorology vs static (H3) | d_spatial_block_s5p_static | d_spatial_block_s5p_met | rmse | 9.538 | 9.410 | -0.128 | -0.289 | 0.058 | False |
| meteorology vs static (H3) | d_spatial_block_s5p_static | d_spatial_block_s5p_met | r2 | 0.272 | 0.292 | 0.019 | -0.008 | 0.044 | False |
| meteorology vs static (H3) | d_leave_country_s5p_static | d_leave_country_s5p_met | rmse | 9.643 | 9.381 | -0.261 | -0.438 | -0.098 | True |
| meteorology vs static (H3) | d_leave_country_s5p_static | d_leave_country_s5p_met | r2 | 0.256 | 0.296 | 0.040 | 0.015 | 0.067 | True |
