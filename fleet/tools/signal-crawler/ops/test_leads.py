"""Run with python3 test_leads.py using psql and standard PG connection variables."""
from pathlib import Path
import subprocess

# Shadow all source tables with synthetic CTEs in a read-only session.
fixture = """
WITH examples(id, body) AS (VALUES
  (1,'Moe rabbit'), (2,'Moe habit'), (3,'MoE 4-bit'),
  (4,'MoE inference'), (5,'MoE routing'), (6,'Moe'), (7,'Qwen4'),
  (8,'MoE GPU'), (9,'MoE quant'), (10,'MoE bits'),
  (11,'Moe won the cosplay modeling contest'), (12,'MoE models'),
  (13,'MoE model'), (14,'MoE modeling for GPU inference'),
  (15,'Moe remodeling project'),
  (16,'News https://example.org/offload'),
  (17,'llama.cpp https://example.org/2070'),
  (18,'Moe (HTTP://example.org/model)'),
  (19,'https://example.org/qwen4 offload https://example.org/2070')),
observations AS (
 SELECT id AS post_uid, id AS record_key, true AS current, true AS searchable,
        now() + interval '1 day' AS retention_deadline,
        now() - id * interval '1 hour' AS observed_at,
        'live-bsky-search-20261228' AS arm_id FROM examples),
live_documents AS (
 SELECT id AS record_key, body,
        now() + (CASE WHEN id=8 THEN -1 ELSE 1 END)*interval '1 day' AS retention_deadline
 FROM examples),
edges AS (
 SELECT id AS src_id, 'record' AS src_type, id AS dst_id, 'artifact' AS dst_type,
        'LINKS_TO' AS edge_kind, NULL::timestamp AS valid_to FROM examples),
artifacts AS (
 SELECT id AS artifact_id, 'https://github.com/example/item' || id AS canonical_url FROM examples),
tombstones(post_uid, record_key) AS (VALUES (9, NULL::integer)),
"""
query = (Path(__file__).resolve().parents[1] / "queries/inference-leads.sql").read_text()
sql = query.replace("WITH qualified AS", fixture + "qualified AS").replace("signal.", "")
rows = subprocess.run(["psql", "-XwqAt", "-v", "ON_ERROR_STOP=1"],
                      input="BEGIN READ ONLY;\n" + sql + "\nROLLBACK;",
                      text=True, capture_output=False, stdout=subprocess.PIPE, check=True).stdout.splitlines()
actual = [(url.split("item")[-1], priority, age)
          for url, priority, count, first, latest, age in (r.split("|") for r in rows)]
expected = [("7", "3", "under_24h"), ("19", "2", "under_24h"), ("3", "1", "under_6h"), ("4", "1", "under_6h"),
            ("5", "1", "under_6h"), ("10", "1", "under_24h"),
            ("12", "1", "under_24h"), ("13", "1", "under_24h"), ("14", "1", "under_24h"),
            ("17", "1", "under_24h")]
if actual != expected:
    raise SystemExit(f"Unexpected review queue: {actual}")
print("PASS: technical context, ambiguous MoE, expiry, tombstone, priority and live age")
