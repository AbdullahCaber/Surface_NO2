"""Sentinel-5P tropospheric NO2 at station points, one value per station-day, via Earth Engine.

Owner: Abdullah (week 1, 3-4 Dec).

TODO
- init(): ee.Initialize(project=os.environ["EE_PROJECT"])
- sample(stations, start, end) -> DataFrame station_id, date, s5p_no2, s5p_version
    * collection = cfg["s5p"]["collection"], band = cfg["s5p"]["band"]
    * per day: mosaic of that day's orbits, reduceRegions at station points
      (scale ~1113 m, the L3 grid), mean reducer
    * export month by month (Export.table.toDrive) rather than getInfo for big ranges
    * empty (cloudy) days -> NaN, never 0; log the share of NaN per country and month
"""
