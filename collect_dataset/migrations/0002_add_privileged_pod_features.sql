-- Migration: 0002_add_privileged_pod_features
-- Date: 2026-03-14
-- Description: Добавляет признаки для детекции T1611 (Container Escape)
--              из requestObject в audit логах (audit policy level >= Request).
--
--   feat_privileged_pod_count — кол-во pod create с privileged/hostPID/hostNetwork/runAsUser=0
--   feat_hostpath_mount_count — кол-во pod с hostPath volume mounts
--   feat_pod_create_rate      — доля pod create events от всех audit events в окне
--
-- Применить:
--   kubectl exec -n ae-monitoring <clickhouse-pod> -- \
--     clickhouse-client --multiquery < migrations/0002_add_privileged_pod_features.sql
--
-- Или через прямое подключение:
--   clickhouse-client --host localhost --port 9000 \
--     --user admin --password <pass> \
--     --multiquery < migrations/0002_add_privileged_pod_features.sql
-- ---------------------------------------------------------------------------

ALTER TABLE features_audit
    ADD COLUMN IF NOT EXISTS feat_privileged_pod_count Float32 DEFAULT 0,
    ADD COLUMN IF NOT EXISTS feat_hostpath_mount_count Float32 DEFAULT 0,
    ADD COLUMN IF NOT EXISTS feat_pod_create_rate      Float32 DEFAULT 0;

-- Проверка
SELECT name, type, default_expression
FROM system.columns
WHERE database = currentDatabase()
  AND table = 'features_audit'
  AND name IN ('feat_privileged_pod_count', 'feat_hostpath_mount_count', 'feat_pod_create_rate');
