-- Migration: 0001_add_cpu_spike_abs
-- Date: 2026-03-11
-- Description: Добавляет два признака в features_metrics для улучшения
--              детекции T1496 (Resource Hijacking / Cryptominer) на кластерах
--              с ненулевым CPU baseline.
--
--   feat_cluster_cpu_load_5m   — load average 5m (промежуточный горизонт)
--   feat_cluster_cpu_spike_abs — max(0, load_1m − load_15m): абсолютный всплеск,
--                                работает даже когда кластер уже нагружен
--                                и ratio load_1m/load_15m не достигает порога 2.0
--
-- Применить:
--   clickhouse-client --host localhost --port 9000 \
--     --user admin --password <pass> \
--     --multiquery < migrations/0001_add_cpu_spike_abs.sql
-- ---------------------------------------------------------------------------

ALTER TABLE features_metrics
    ADD COLUMN IF NOT EXISTS feat_cluster_cpu_load_5m   Float32 DEFAULT 0,
    ADD COLUMN IF NOT EXISTS feat_cluster_cpu_spike_abs Float32 DEFAULT 0;

-- Проверка
SELECT name, type, default_expression
FROM system.columns
WHERE database = currentDatabase()
  AND table = 'features_metrics'
  AND name IN ('feat_cluster_cpu_load_5m', 'feat_cluster_cpu_spike_abs');
