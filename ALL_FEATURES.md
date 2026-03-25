Отлично, теперь полная картина. Разбираю все 72 признака по модальностям и покрытию сценариев:

---

## Полный список признаков (72 штуки)

### 🔐 Audit (19) — K8s API Server
| Признак | Что измеряет |
|---|---|
| `feat_exec_events_count` | Количество kubectl exec/attach/portforward |
| `feat_portforward_count` | Port-forward запросы |
| `feat_secrets_access_count` | Обращения к Secret ресурсам |
| `feat_secrets_list_count` | LIST запросы к secrets |
| `feat_secrets_list_ratio` | Доля secrets-запросов от всех |
| `feat_token_request_count` | Запросы SA токенов |
| `feat_watch_sensitive` | WATCH на чувствительные ресурсы |
| `feat_rbac_change_count` | Изменения RBAC (Role/Binding) |
| `feat_write_sensitive_count` | Запись в чувствительные ресурсы |
| `feat_cross_namespace_access` | Обращения между namespace |
| `feat_new_pod_count` | Новые поды за окно |
| `feat_failed_requests_count` | Отказы API (403, 401, 404) |
| `feat_denied_count` | Явные DENY ответы |
| `feat_failed_ratio` | Доля неуспешных запросов |
| `feat_anonymous_count` | Анонимные обращения |
| `feat_unique_users_count` | Уникальные пользователи/SA |
| `feat_unique_source_ips` | Уникальные исходящие IP |
| `feat_unusual_agents_count` | Нестандартные User-Agent |
| `feat_total_events` | Общая активность API |

### 📋 Logs (8) — Drain3 + Falco
| Признак | Что измеряет |
|---|---|
| `feat_unseen_templates` | Новые шаблоны логов (неизвестный паттерн) |
| `feat_unseen_ratio` | Доля новых шаблонов |
| `feat_error_count` | Строки с ERROR/FATAL/CRITICAL |
| `feat_error_ratio` | Доля ошибок в логах |
| `feat_warn_count` | Строки с WARN |
| `feat_falco_alerts` | Все алерты Falco |
| `feat_falco_critical` | Критические алерты Falco |
| `feat_total_log_lines` | Объём логов за окно |

### 📊 Metrics (31) — Kubernetes + Cluster
| Признак | Что измеряет |
|---|---|
| `feat_container_restarts` | Рестарты контейнеров (сумма) |
| `feat_container_restarts_max` | Макс рестартов одного контейнера |
| `feat_pods_not_ready` | Поды не в Ready |
| `feat_pods_running/pending/failed/succeeded/total` | Состояния подов |
| `feat_deployment_deficit` | desired − available по Deployment |
| `feat_replicaset_deficit` | desired − available по ReplicaSet |
| `feat_statefulset_deficit` | то же для StatefulSet |
| `feat_daemonset_deficit` | то же для DaemonSet |
| `feat_cpu_requests_cores` | CPU requests в namespace |
| `feat_mem_requests_bytes` | Memory requests |
| `feat_cpu_limits_cores` | CPU limits |
| `feat_mem_limits_bytes` | Memory limits |
| `feat_job_failed/active/successful_pods` | Job поды |
| `feat_crashloop_signal` | Бинарный: есть crashloop (restarts ≥ 5) |
| `feat_pending_ratio` | pending / total |
| `feat_failed_ratio` | failed / total |
| `feat_workload_instability` | (deploy+rs deficit) / total pods |
| `feat_resource_pressure` | cpu_requests / cpu_limits |
| `feat_cluster_cpu_load_avg` | Средняя нагрузка кластера |
| `feat_cluster_cpu_load_5m` | 5-минутная нагрузка |
| `feat_cluster_cpu_spike` | load_1m / load_15m (ratio) |
| `feat_cluster_cpu_spike_abs` | max(0, load_1m − load_15m) |
| `feat_cluster_mem_used_bytes` | Память кластера |
| `feat_cluster_net_bytes_out` | Исходящий трафик кластера |
| `feat_cluster_disk_write` | Запись на диск (cluster-wide) |

### 🌐 Network (14) — Cilium L3/L4
| Признак | Что измеряет |
|---|---|
| `feat_total_flows` | Общее число сетевых потоков |
| `feat_dropped_flows` | Потоки заблокированные Cilium |
| `feat_dropped_ratio` | Доля заблокированных |
| `feat_external_ingress` | Входящий внешний трафик |
| `feat_external_egress` | Исходящий внешний трафик |
| `feat_unique_external_dst` | Уникальные внешние адреса назначения |
| `feat_lateral_flow_count` | Трафик между namespace |
| `feat_dns_query_count` | DNS запросы |
| `feat_dns_unique_domains` | Уникальные DNS домены |
| `feat_syn_count` | SYN пакеты (port scan сигнал) |
| `feat_port_diversity_ratio` | Разброс портов назначения |
| `feat_wellknown_ports_scanned` | Попытки на известные порты |
| `feat_suspicious_port_hits` | Попытки на подозрительные порты |
| `feat_icmp_count` | ICMP пакеты (ping sweep) |

---

## Покрытие по сценариям атак

| Сценарий | MITRE | Ключевые признаки | Покрытие |
|---|---|---|---|
| **s1** cryptominer | T1496 | `cluster_cpu_spike`, `resource_pressure`, `new_pod_count`, `external_egress` | ✅ Отличное |
| **s2** secrets_enum | T1552 | `secrets_access_count`, `secrets_list_count`, `watch_sensitive` | ✅ Отличное |
| **s3** privileged_pod | T1611 | `falco_alerts`, `falco_critical`, `cluster_disk_write`, `new_pod_count` | ✅ Отличное |
| **s4** network_scan | T1046 | `syn_count`, `port_diversity_ratio`, `wellknown_ports_scanned`, `icmp_count` | ✅ Отличное |
| **s5** exec_storm | T1609 | `exec_events_count`, `total_events` | ⚠️ Среднее |
| **s6** lateral_move | T1210 | `cross_namespace_access`, `lateral_flow_count`, `rbac_change_count` | ✅ Отличное |
| **s7** oom_control | *control* | `container_restarts`, `crashloop_signal` | — FP тест |
| **s8** http_error_storm | T1190 | `error_count`, `error_ratio`, `falco_alerts` | ⚠️ Слабое |
| **s9** rbac_escalation | T1098 | `rbac_change_count`, `write_sensitive_count`, `denied_count` | ✅ Отличное |
| **s10** exfiltration | T1041 | `external_egress`, `dns_unique_domains`, `cluster_net_bytes_out` | ✅ Хорошее |
| **s11** brute_force | T1110 | `failed_requests_count`, `denied_count`, `anonymous_count` | ✅ Отличное |

---

## Итог: достаточно ли?

**Да, для ВКР более чем достаточно.** 72 признака из 4 независимых источников — это серьёзный multimodal датасет.

**Два реальных слабых места:**

1. **s8 (HTTP error storm)** — HTTP-специфичных признаков (4xx/5xx count) нет в `features_network` (там только Cilium L3/L4). Сигнал будет только через `feat_error_count` из логов. Детекция возможна, но менее уверенная.

2. **s5 (exec_storm)** — только `feat_exec_events_count` из audit напрямую покрывает этот сценарий. Если атака тихая (редкие exec), порог может не сработать.

Оба пункта — хороший материал для раздела **"Анализ результатов"** в ВКР: можно показать на confusion matrix, какие атаки детектируются хуже и почему.