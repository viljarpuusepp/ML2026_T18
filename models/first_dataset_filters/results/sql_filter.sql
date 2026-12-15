-- Rows matching this condition are REMOVED.
-- Per-second columns (rows_in_sec, cells_in_sec, networks_in_sec,
-- cell_share_in_sec), if used, come from window functions
-- PARTITION BY device_id, TIMESTAMP_TRUNC(timestamp, SECOND) - no ORDER BY.
WHERE
  ((application_name IS NULL OR application_name <> 'S1-AP')
     AND server = 'E-AMF1')
OR (application_name = 'S1-AP'
     AND device_interface_type = 'N1')
