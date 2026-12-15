-- Majority filter: remove a record if its circle overlaps fewer than half of the
-- records that the same device has in the same minute.
--
-- It only groups by device and minute, so the input does not have to be sorted.
-- If a record arrives late, only its own minute has to be calculated again.
-- Minutes with fewer than 3 records are left alone, because there is no majority.
--
-- Input:  records(device, step, epoch_s, latitude, longitude, outer_radius)
--         epoch_s is the time in seconds. In PostgreSQL: EXTRACT(EPOCH FROM timestamp)
--         outer_radius is in metres
-- Output: device, step, remove (1 = remove the record)
--
-- Tested with SQLite in filters.py. It uses only common functions, but it has not been
-- run on PostgreSQL or on Reach-U's database.

WITH clean AS (
    SELECT device, step, FLOOR(epoch_s / 60) AS minute, latitude, longitude,
           CASE WHEN outer_radius > 0 THEN outer_radius ELSE 0 END AS radius
    FROM records
),
-- Records at the same place count together, which keeps the self-join small.
spots AS (
    SELECT device, minute, latitude, longitude, radius, COUNT(*) AS n
    FROM clean
    GROUP BY device, minute, latitude, longitude, radius
),
support AS (
    SELECT a.device, a.minute, a.latitude, a.longitude, a.radius,
           SUM(b.n) AS records_in_minute,
           SUM(CASE WHEN 2 * 6371008.8 * ASIN(SQRT(
                             POWER(SIN(RADIANS(b.latitude - a.latitude) / 2), 2)
                             + COS(RADIANS(a.latitude)) * COS(RADIANS(b.latitude))
                             * POWER(SIN(RADIANS(b.longitude - a.longitude) / 2), 2)))
                         <= a.radius + b.radius
                    THEN b.n ELSE 0 END) AS overlapping
    FROM spots a
    JOIN spots b ON b.device = a.device AND b.minute = a.minute
    GROUP BY a.device, a.minute, a.latitude, a.longitude, a.radius
)
SELECT c.device, c.step,
       CASE WHEN s.records_in_minute >= 3 AND 2 * s.overlapping < s.records_in_minute
            THEN 1 ELSE 0 END AS remove
FROM clean c
JOIN support s
  ON s.device = c.device AND s.minute = c.minute
 AND s.latitude = c.latitude AND s.longitude = c.longitude AND s.radius = c.radius;
