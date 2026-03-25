CREATE TABLE IF NOT EXISTS cilium_netflow ON CLUSTER default
(
    timestamp             DateTime64(9),
    verdict               Nullable(String),
    source_ip             Nullable(String),
    destination_ip        Nullable(String),
    source_id             Nullable(Int64),
    source_pod            Nullable(String),
    source_workloads      Nullable(String),
    source_namespace      Nullable(String),
    destination_id        Nullable(Int64),
    destination_pod       Nullable(String),
    destination_namespace Nullable(String),
    destination_workloads Nullable(String),
    flow_summary          Nullable(String),
    raw_json              Map(String, String)
) ENGINE = MergeTree
      ORDER BY timestamp;

CREATE MATERIALIZED VIEW IF NOT EXISTS cilium_netflow_mv ON CLUSTER default
            TO cilium_netflow AS
SELECT
    Timestamp AS timestamp,
    CAST(JSONExtractString(Body, 'flow', 'verdict'), 'Nullable(String)') AS verdict,
    CAST(JSONExtractString(Body, 'flow', 'IP', 'source'), 'Nullable(String)') AS source_ip,
    CAST(JSONExtractString(Body, 'flow', 'IP', 'destination'), 'Nullable(String)') AS destination_ip,
    CAST(JSONExtractInt(Body, 'flow', 'source', 'ID'), 'Nullable(Int64)') AS source_id,
    CAST(JSONExtractString(Body, 'flow', 'source', 'pod_name'), 'Nullable(String)') AS source_pod,
    CAST(
            JSONExtractString(
                    JSONExtractRaw(Body, 'flow', 'source', 'workloads[0]'),
                    'name'
            ),
            'Nullable(String)'
    ) AS source_workloads,
    CAST(JSONExtractString(Body, 'flow', 'source', 'namespace'), 'Nullable(String)') AS source_namespace,
    CAST(JSONExtractInt(Body, 'flow', 'destination', 'ID'), 'Nullable(Int64)') AS destination_id,
    CAST(JSONExtractString(Body, 'flow', 'destination', 'pod_name'), 'Nullable(String)') AS destination_pod,
    CAST(JSONExtractString(Body, 'flow', 'destination', 'namespace'), 'Nullable(String)') AS destination_namespace,
    CAST(
            JSONExtractString(
                    JSONExtractRaw(Body, 'flow', 'destination', 'workloads[0]'),
                    'name'
            ),
            'Nullable(String)'
    ) AS destination_workloads,
    CAST(JSONExtractString(Body, 'flow', 'Summary'), 'Nullable(String)') AS flow_summary,
    JSONExtractKeysAndValuesRaw(Body) AS raw_json
FROM cilium_netflow_raw;