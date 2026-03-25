# Attack Scenarios — MIDAS

Скрипты для инъекции контролируемых атак и генерации меток датасета.

---

## Быстрый старт (Windows)

```powershell
# Терминал 1 — port-forward, держать открытым
kubectl port-forward -n ae-monitoring svc/clickstack-clickhouse 9000:9000

# Терминал 2 — запуск всех атак + экспорт датасета
cd <project-root>
venv\Scripts\activate
.\attacks\run_all_attacks.ps1
```

Скрипт сам создаст namespace, запустит все 11 сценариев и экспортирует датасет.
Общее время: **~7-8 часов**.

---

## Подготовка: namespace с фиктивными workloads

Атаки запускаются в изолированном namespace `victim-app` с тремя фиктивными
сервисами (nginx, python, busybox). Это нужно для:
- S5 exec storm — нужны работающие поды с `/bin/sh`
- чистоты эксперимента — не затрагиваем реальные workloads

```bash
# Создать один раз перед первым запуском
kubectl apply -f attacks/setup_victim_ns.yaml

# Проверить
kubectl get pods -n victim-app
# Ожидается: victim-web (x2), victim-api (x1), victim-worker (x1) — все Running

# Удалить после завершения всех экспериментов
kubectl delete namespace victim-app
```

---

## Структура

```
attacks/
├── run_attack.py             # Оркестратор — запуск одного сценария
├── run_all_attacks.ps1       # Запуск всех атак + экспорт (Windows PowerShell)
├── setup_victim_ns.yaml      # Namespace victim-app с фиктивными подами
├── attack_labels.csv         # Генерируется автоматически при запуске атак
└── scenarios/
    ├── s1_cryptominer.py     # T1496 Resource Hijacking
    ├── s2_secrets_enum.py    # T1552 Credential Access
    ├── s3_privileged_pod.py  # T1611 Escape to Host
    ├── s4_network_scan.py    # T1046 Network Discovery
    ├── s5_exec_storm.py      # T1609 Container Exec
    ├── s6_lateral_move.py    # T1210 Lateral Movement
    ├── s7_oom_control.py     # CONTROL (OOMKill — не атака, FP measurement)
    ├── s8_http_error_storm.py# T1190 Exploit Public App
    ├── s9_rbac_escalation.py # T1098 Account Manipulation
    ├── s10_exfiltration.py   # T1041 Exfiltration over C2
    └── s11_brute_force.py    # T1110 Brute Force
```

---

## Все сценарии

| # | Сценарий | MITRE | Длит. | Главные признаки |
|---|----------|-------|-------|-----------------|
| S1 | CPU-бёрнер + outbound на mining ports | T1496 | 5 мин | `feat_cluster_cpu_spike_abs`, `feat_external_egress` |
| S2 | Mass GET/LIST secrets via Job | T1552 | 2 мин | `feat_secrets_access_count`, `feat_watch_sensitive` |
| S3 | Privileged pod hostPID + hostPath | T1611 | 3 мин | `feat_new_pod_count`, `feat_write_sensitive_count` |
| S4 | nmap SYN scan cluster CIDR | T1046 | 3 мин | `feat_syn_count`, `feat_port_diversity_ratio` |
| S5 | kubectl exec storm в 5 namespace | T1609 | 5 мин | `feat_exec_events_count`, `feat_cross_namespace_access` |
| S6 | Cross-namespace SA + service probe | T1210 | 4 мин | `feat_cross_namespace_access`, `feat_lateral_flow_count` |
| S7 | OOMKill crashloop (**CONTROL**) | — | 5 мин | `feat_crashloop_signal`, `feat_container_restarts_max` |
| S8 | HTTP path fuzzing + error storm | T1190 | 4 мин | `feat_error_count`, `feat_unseen_templates` |
| S9 | ClusterRoleBinding cluster-admin | T1098 | 2 мин | `feat_rbac_change_count`, `feat_write_sensitive_count` |
| S10 | Large outbound transfer + DNS fan-out | T1041 | 3 мин | `feat_external_egress`, `feat_dns_unique_domains` |
| S11 | 200+ invalid auth → K8s API | T1110 | 3 мин | `feat_failed_requests_count`, `feat_failed_ratio` |

**S7** — контрольный сценарий (не атака). Нужен для FP measurement и обучения
L3 LLM-классификатора различать `security` vs `operational`.

---

## MITRE ATT&CK покрытие

```
T1496 Resource Hijacking      → S1  (Metrics + Network + Audit)
T1552 Credential Access       → S2  (Audit)
T1611 Escape to Host          → S3  (Audit + Metrics)
T1046 Network Discovery       → S4  (Network)
T1609 Container Exec          → S5  (Audit)
T1210 Lateral Movement        → S6  (Audit + Network)
T1190 Exploit Public App      → S8  (Logs + Network + Metrics)
T1098 Account Manipulation    → S9  (Audit)
T1041 Exfiltration over C2    → S10 (Network + Metrics)
T1110 Brute Force             → S11 (Audit + Network)
T1610 Deploy Container        → S1  (Audit + Metrics)
CONTROL Operational incident  → S7  (Metrics + Logs)
```

---

## Запуск вручную (один сценарий)

```powershell
# Посмотреть все сценарии
python attacks/run_attack.py --list

# Dry-run (проверить без выполнения)
python attacks/run_attack.py --scenario s1_cryptominer --namespace victim-app --dry-run

# Один сценарий, 5 прогонов
python attacks/run_attack.py --scenario s1_cryptominer --namespace victim-app --runs 5 --pause 180

# Посмотреть накопленные метки
python attacks/run_attack.py --show-labels
```

---

## Порядок групп в `run_all_attacks.ps1`

| Группа | Сценарии | Пауза после |
|--------|----------|------------|
| 1 — Audit-based | S2, S9, S5, S11 | 5 мин |
| 2 — Network-based | S4, S6, S10 | 5 мин |
| 3 — Resource-heavy | S1, S3, S8 | — |
| 4 — Control | S7 | — |

---

## Экспорт датасета

После атак — одна команда делает всё (export → join → метки):

```powershell
# port-forward должен быть открыт
python collect_dataset/export_dataset.py --hours 168
```

Результат:
- `dataset/features_joined.parquet` — 72 признака, без меток
- `dataset/features_labeled.parquet` — то же + `label` (0/1) + `mitre`

---

## Формат `attack_labels.csv`

```
scenario,namespace,start_utc,end_utc,mitre_technique,type,run_id
s1_cryptominer,victim-app,2026-03-11 10:00:00,2026-03-11 10:05:00,T1496,attack,a1b2c3d4
s7_oom_control,victim-app,2026-03-11 11:00:00,2026-03-11 11:05:00,CONTROL,control,e5f6g7h8
```

Строки с `type=control` не помечаются как атаки при наложении меток.

---

## Требования

- `kubectl` настроен на кластер
- Права `cluster-admin` (для ClusterRole в S2, S6, S9)
- Python 3.10+ с активированным venv
- `victim-app` namespace создан (`kubectl apply -f attacks/setup_victim_ns.yaml`)
- port-forward к ClickHouse для экспорта датасета
