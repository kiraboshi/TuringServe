-- Run with psql -X -v ON_ERROR_STOP=1. A healthy process can hide failed writes.
-- A successful scan may find zero new records. Report that separately.
WITH expected(arm_id) AS (
  VALUES ('live-bsky-search-20261228'), ('live-mastodon-tag-20261228')
)
SELECT e.arm_id, a.state, r.run_id, r.finished_at AT TIME ZONE 'UTC' AS finished_utc,
       r.status, r.pages_ok, r.pages_failed, r.records_seen, r.records_new,
       plan.expected_pages, actual.distinct_ok_urls,
       CASE WHEN a.state IS DISTINCT FROM 'active' THEN 'inactive or missing'
            WHEN r.finished_at IS NULL THEN 'no completed scan'
            WHEN r.finished_at < now() - interval '15 minutes' THEN 'stale'
            WHEN r.status IS DISTINCT FROM 'ok' OR coalesce(r.pages_ok, 0) < 1
                 OR r.pages_failed > 0 THEN 'degraded'
            WHEN coalesce(plan.expected_pages, 0) < 1 THEN 'unknown plan'
            WHEN actual.distinct_ok_urls <> plan.expected_pages
                 OR r.pages_ok <> plan.expected_pages THEN 'coverage mismatch'
            ELSE 'fresh' END AS health
FROM expected e
LEFT JOIN signal.arms a USING (arm_id)
LEFT JOIN LATERAL (
  SELECT * FROM signal.fetch_runs f
  WHERE f.arm_id = e.arm_id AND f.finished_at IS NOT NULL
  ORDER BY f.finished_at DESC, f.run_id DESC LIMIT 1
) r ON true
-- The current collector requests one page per query or instance/tag pair.
-- Distinct URL counts detect missing and repeated pages, not substitutions.
CROSS JOIN LATERAL (
  SELECT CASE e.arm_id WHEN 'live-bsky-search-20261228'
         THEN jsonb_array_length(r.completeness->'queries')
         ELSE jsonb_array_length(r.completeness->'instances')
              * jsonb_array_length(r.completeness->'tags') END AS expected_pages
) plan
CROSS JOIN LATERAL (
  SELECT count(DISTINCT url) FILTER (WHERE http_status = 200) AS distinct_ok_urls
  FROM signal.fetch_requests WHERE run_id = r.run_id
) actual ORDER BY e.arm_id;

-- Cursor writes track ingested items. A successful empty page does not
-- necessarily advance a cursor. Historical partitions may still be present.
SELECT arm_id, count(*) AS known_partitions,
       count(*) FILTER (WHERE incomplete) AS incomplete,
       count(*) FILTER (WHERE updated_at > now() - interval '15 minutes') AS recently_written
FROM signal.cursors WHERE arm_id IN ('live-bsky-search-20261228','live-mastodon-tag-20261228')
GROUP BY arm_id ORDER BY arm_id;

SELECT count(*) AS duplicate_current_post_uids
FROM (SELECT post_uid FROM signal.observations
      WHERE current GROUP BY post_uid HAVING count(*) > 1) AS duplicates;

-- Scope totals to the same eligible live population as the ranked queue.
SELECT coalesce(o.arm_id, 'live total') AS source,
       count(*) AS eligible_observations, count(DISTINCT o.post_uid) AS distinct_post_uids
FROM signal.observations o JOIN signal.live_documents d USING (record_key)
WHERE o.current AND o.searchable AND o.retention_deadline > now()
  AND d.retention_deadline > now()
  AND o.arm_id IN ('live-bsky-search-20261228','live-mastodon-tag-20261228')
  AND NOT EXISTS (SELECT FROM signal.tombstones t WHERE t.post_uid = o.post_uid
                  AND (t.record_key IS NULL OR t.record_key = o.record_key))
GROUP BY ROLLUP(o.arm_id) ORDER BY o.arm_id;
