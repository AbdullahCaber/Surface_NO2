"""EEA ground stations: hourly NO2 -> no2_overpass, no2_daily, n_hours, verified + metadata.

Owner: Abdullah (week 1, 3-4 Dec).

TODO
- download(cfg, raw_dir): `airbase` client, NO2 only, cfg["countries"], verified (E1a)
  and unverified (E2a) data from cfg period start. Also station metadata
  (download_metadata) -> station_type, station_area, lat, lon.
- to_station_day(hourly, metadata, cfg) -> DataFrame in the schema:
    * convert timestamps to local time per station before taking hours
    * no2_overpass = mean of local hours cfg["target"]["overpass_hours_local"],
      NaN if fewer than min_hours_overpass valid hours
    * no2_daily = daily mean, NaN if fewer than min_hours_daily valid hours
    * verified = True for E1a rows, False for E2a
    * map EEA station type/area codes to the schema's lowercase values
- validate the result with no2.schema.validate(df, partial=True)
"""
