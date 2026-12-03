"""Join all sources into the station_day table.

Owner: Abdullah (week 1, 5 Dec).

TODO
- build_station_day(eea, s5p, era5, static) -> DataFrame
    * left join on (station_id, date) starting from EEA (the target defines the rows)
    * static columns joined on station_id
    * no2.schema.validate(df) before writing
- write partitioned parquet: data/processed/station_day/year=YYYY/country=XX/part.parquet
- print a short report: rows, stations per country, share of NaN s5p_no2 per country and month
"""
