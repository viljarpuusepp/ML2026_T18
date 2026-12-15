-- Feature set A: single-row attributes. No sorting, no grouping.
-- PostgreSQL syntax. Table name `events` is a placeholder.
-- This query returns the rows the filter REMOVES.
-- For the cleaned data use: WHERE NOT ( ...same condition... )
SELECT *
FROM events
WHERE (message_name = '5GMM-SEC-MODE-CNTRL'
       AND server = 'W-AMF2')
;
