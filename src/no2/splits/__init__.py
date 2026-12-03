"""Train/test split protocols. All of them must guarantee that no station is in both sets.

Owner: Koray (week 1, 3-4 Dec).

TODO: one function per protocol, each returning (train_index, test_index) pairs:
- random(df, test_size, seed)                      -> grouped by station_id
- spatial_block(df, block_km, buffer_km, n_folds)  -> grid blocks, buffer stations dropped
- temporal(df, train_years, val_years, test_years) -> by date
- leave_country(df)                                -> one fold per country
Test with tests/: build a tiny fake table and assert no station_id overlaps.
"""
