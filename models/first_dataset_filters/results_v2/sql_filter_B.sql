-- Feature set B: time-bucket features. GROUP BY only, no ORDER BY on the table.
-- One device in this sample: add device_id to every GROUP BY / PARTITION BY / JOIN.
-- PostgreSQL syntax. Table name `events` is a placeholder.
-- This query returns the rows the filter REMOVES.
-- For the cleaned data use: WHERE NOT ( ...same condition... )
WITH base AS (
  SELECT e.*,
         floor(extract(epoch FROM "timestamp"))      AS sec_id,
         floor(extract(epoch FROM "timestamp") / 10) AS ten_id
  FROM events e
),
sec_stats AS (
  SELECT sec_id, count(*) AS rows_in_sec, count(DISTINCT eci_nci) AS cells_in_sec,
         count(DISTINCT network) AS networks_in_sec,
         percentile_cont(0.5) WITHIN GROUP (ORDER BY latitude)  AS med_lat,
         percentile_cont(0.5) WITHIN GROUP (ORDER BY longitude) AS med_lon
  FROM base GROUP BY sec_id
),
sec_cell AS (
  SELECT sec_id, eci_nci, count(*) AS cell_rows FROM base GROUP BY sec_id, eci_nci
),
ten_stats AS (
  SELECT ten_id, count(*) AS rows_in_10s, count(DISTINCT eci_nci) AS cells_in_10s,
         percentile_cont(0.5) WITHIN GROUP (ORDER BY latitude)  AS med_lat10,
         percentile_cont(0.5) WITHIN GROUP (ORDER BY longitude) AS med_lon10
  FROM base GROUP BY ten_id
),
ten_cell AS (
  SELECT ten_id, eci_nci, count(*) AS cell_rows10 FROM base GROUP BY ten_id, eci_nci
),
joined AS (
  SELECT b.*, s.rows_in_sec, s.cells_in_sec, s.networks_in_sec,
         sc.cell_rows * 1.0 / s.rows_in_sec AS cell_share_in_sec,
         2 * 6371000 * asin(sqrt(least(1, power(sin(radians(s.med_lat - b.latitude) / 2), 2) + cos(radians(b.latitude)) * cos(radians(s.med_lat)) * power(sin(radians(s.med_lon - b.longitude) / 2), 2)))) AS dist_to_sec_median_m,
         t.cells_in_10s,
         tc.cell_rows10 * 1.0 / t.rows_in_10s AS cell_share_in_10s,
         2 * 6371000 * asin(sqrt(least(1, power(sin(radians(t.med_lat10 - b.latitude) / 2), 2) + cos(radians(b.latitude)) * cos(radians(t.med_lat10)) * power(sin(radians(t.med_lon10 - b.longitude) / 2), 2)))) AS dist_to_10s_median_m
  FROM base b
  JOIN sec_stats s  ON s.sec_id = b.sec_id
  JOIN sec_cell  sc ON sc.sec_id = b.sec_id AND sc.eci_nci = b.eci_nci
  JOIN ten_stats t  ON t.ten_id = b.ten_id
  JOIN ten_cell  tc ON tc.ten_id = b.ten_id AND tc.eci_nci = b.eci_nci
),
features AS (
  SELECT j.*, max(dist_to_sec_median_m) OVER (PARTITION BY sec_id) AS spread_in_sec_m
  FROM joined j
)
SELECT *
FROM features
WHERE (dist_to_sec_median_m > 17099.693)
;
