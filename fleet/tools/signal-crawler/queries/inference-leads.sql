-- A review queue, never evidence of a performance gain. No social text or handles.
-- Relevance = topic keywords only. Live age = earliest qualifying current observation age, separate from relevance.
-- Ambiguous "moe" matches (e.g. anime/name noise) are excluded unless the post
-- also has technical context; genuine MoE inference posts are retained.
WITH qualified AS (
 SELECT a.canonical_url AS url, o.post_uid, o.observed_at,
        CASE WHEN prose.body ~* '(qwen[- ]?4|turingserve|sm_?75|2070)' THEN 3
             WHEN prose.body ~* '(expert cach|offload|speculative decoding|kv cach)' THEN 2
             ELSE 1 END AS relevance
 FROM signal.observations o
 JOIN signal.live_documents d USING (record_key)
 JOIN signal.edges e ON e.src_id=o.record_key AND e.src_type='record'
   AND e.dst_type='artifact' AND e.edge_kind='LINKS_TO' AND e.valid_to IS NULL
 JOIN signal.artifacts a ON a.artifact_id=e.dst_id
 -- Score prose once per joined row. Keep the original artifact edges intact.
 CROSS JOIN LATERAL (
   SELECT regexp_replace(d.body, 'https?://[^[:space:]]+', ' ', 'gi') AS body
   OFFSET 0
 ) prose
 WHERE o.current AND o.searchable AND o.retention_deadline>now()
   AND d.retention_deadline>now() AND o.arm_id IN ('live-bsky-search-20261228','live-mastodon-tag-20261228')
   AND NOT EXISTS (SELECT FROM signal.tombstones t WHERE t.post_uid=o.post_uid
                   AND (t.record_key IS NULL OR t.record_key=o.record_key))
   AND (prose.body ~* '(llama[.]cpp|qwen[- ]?4|turingserve|sm_?75|2070|expert cach|offload|speculative decoding|kv cach)'
        OR (prose.body ~* '(^|[^a-z])moe([^a-z]|$)'
            AND prose.body ~* '(inference|\mmodels?\M|expert|quant|gguf|vllm|sglang|offload|cache|memory|gpu|sparse|routing|precision|\mbits?\M|llama|qwen|deepseek|turingserve|sm_?75|2070)'))
   AND a.canonical_url ~ '^https://(github[.]com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(/pull/[0-9]+)?|arxiv[.]org/abs/[0-9]{4}[.][0-9]{4,5}(v[0-9]+)?)$'
)
SELECT url, max(relevance) AS topic_priority, count(DISTINCT post_uid) AS linked_posts,
       min(observed_at) AT TIME ZONE 'UTC' AS earliest_live_utc,
       max(observed_at) AT TIME ZONE 'UTC' AS latest_observation_utc,
       CASE WHEN min(observed_at) > now() - interval '6 hours' THEN 'under_6h'
            WHEN min(observed_at) > now() - interval '24 hours' THEN 'under_24h'
            ELSE 'older' END AS live_age
FROM qualified GROUP BY url
ORDER BY topic_priority DESC, earliest_live_utc DESC, url LIMIT 40;
