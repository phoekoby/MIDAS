# Migrations

Инкрементальные изменения схемы ClickHouse. `init_feature_tables.sql` — эталонное
состояние для чистого разворота; миграции — для обновления существующей таблицы.

## Формат имён

```
NNNN_short_description.sql
```

## Применение

```bash
# Одна миграция
clickhouse-client --host localhost --port 9000 \
  --user admin --password <pass> \
  --multiquery < collect_dataset/migrations/0001_add_cpu_spike_abs.sql

# Все миграции по порядку (PowerShell)
Get-ChildItem collect_dataset/migrations/*.sql | Sort-Object Name | ForEach-Object {
    Write-Host "Applying $($_.Name)..."
    clickhouse-client --host localhost --port 9000 --user admin --password <pass> --multiquery < $_.FullName
}
```

## История

| # | Файл | Таблица | Изменение |
|---|------|---------|-----------|
| 0001 | `0001_add_cpu_spike_abs.sql` | `features_metrics` | `feat_cluster_cpu_load_5m`, `feat_cluster_cpu_spike_abs` |
