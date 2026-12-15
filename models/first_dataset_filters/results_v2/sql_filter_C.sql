-- Feature set C: previous-record features. Needs ORDER BY timestamp.
-- `step` only breaks ties between equal timestamps (use any unique id).
-- One device in this sample: add PARTITION BY device_id to the window.
-- PostgreSQL syntax. Table name `events` is a placeholder.
-- This query returns the rows the filter REMOVES.
-- For the cleaned data use: WHERE NOT ( ...same condition... )
WITH lagged AS (
  SELECT e.*,
         lag(latitude, 1)  OVER w AS lat1, lag(longitude, 1) OVER w AS lon1,
         lag(latitude, 2)  OVER w AS lat2, lag(longitude, 2) OVER w AS lon2,
         lag(latitude, 3)  OVER w AS lat3, lag(longitude, 3) OVER w AS lon3,
         lag("timestamp")  OVER w AS ts1,
         lag(eci_nci)      OVER w AS cell1,
         lag(network)      OVER w AS net1
  FROM events e
  WINDOW w AS (ORDER BY "timestamp", step)
),
dist AS (
  SELECT l.*,
         -- CASE, not coalesce: least(1, NULL) returns 1, so the distance would not be NULL
         CASE WHEN lat1 IS NULL THEN 0 ELSE 2 * 6371000 * asin(sqrt(least(1, power(sin(radians(lat1 - latitude) / 2), 2) + cos(radians(latitude)) * cos(radians(lat1)) * power(sin(radians(lon1 - longitude) / 2), 2)))) END AS dist_prev_m,
         CASE WHEN lat2 IS NULL THEN 0 ELSE 2 * 6371000 * asin(sqrt(least(1, power(sin(radians(lat2 - latitude) / 2), 2) + cos(radians(latitude)) * cos(radians(lat2)) * power(sin(radians(lon2 - longitude) / 2), 2)))) END AS dist_prev2_m,
         CASE WHEN lat3 IS NULL THEN 0 ELSE 2 * 6371000 * asin(sqrt(least(1, power(sin(radians(lat3 - latitude) / 2), 2) + cos(radians(latitude)) * cos(radians(lat3)) * power(sin(radians(lon3 - longitude) / 2), 2)))) END AS dist_prev3_m,
         coalesce(extract(epoch FROM "timestamp") - extract(epoch FROM ts1), 0) AS gap_prev_s,
         CASE WHEN eci_nci = cell1 THEN 1 ELSE 0 END AS same_cell_prev,
         CASE WHEN network <> net1 THEN 1 ELSE 0 END AS network_changed_prev
  FROM lagged l
),
features AS (
  SELECT d.*,
         least(dist_prev_m, dist_prev2_m, dist_prev3_m) AS min_dist_prev3_m,
         least(dist_prev_m / greatest(gap_prev_s, 0.001) * 3.6, 10000000) AS speed_prev_kmh
  FROM dist d
)
SELECT *
FROM features
WHERE (dist_prev_m > 18298.434
       AND speed_prev_kmh > 1221034.312)
;
