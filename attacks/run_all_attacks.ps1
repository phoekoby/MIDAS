# run_all_attacks.ps1 — Запуск всех атак последовательно
# =========================================================
# Использование:
#   cd <project-root>
#   .\attacks\run_all_attacks.ps1
#
# Требования:
#   - kubectl настроен и работает
#   - venv активирован (или запускать из него)
#   - port-forward к ClickHouse открыт в отдельном терминале:
#       kubectl port-forward -n ae-monitoring svc/clickstack-clickhouse 9000:9000

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# ── Конфиг ───────────────────────────────────────────────────────────────────
$NAMESPACE  = "victim-app"
$RUNS       = 3
$PAUSE      = 120   # секунд между прогонами одного сценария
$PAUSE_S1   = 180   # s1 криптомайнер чуть дольше
$PYTHON     = "python"
$ROOT       = Split-Path $PSScriptRoot -Parent   # MIDAS/

# # Set CLICKHOUSE_PASSWORD via environment variable before running
# if (-not $env:CLICKHOUSE_PASSWORD) {
#     Write-Error "CLICKHOUSE_PASSWORD environment variable not set. Export it first."
#     exit 1
# }

# ── Лог-файл ─────────────────────────────────────────────────────────────────
$LogFile = Join-Path $ROOT "attacks\run_all_attacks.log"
$StartTime = Get-Date

function Log {
    param([string]$Msg, [string]$Color = "White")
    $ts = (Get-Date).ToString("HH:mm:ss")
    $line = "[$ts] $Msg"
    Write-Host $line -ForegroundColor $Color
    Add-Content -Path $LogFile -Value $line
}

# ── Проверки перед стартом ────────────────────────────────────────────────────
function Check-Prerequisites {
    Log "=== Проверка предварительных условий ===" "Cyan"

    # kubectl
    if (-not (Get-Command kubectl -ErrorAction SilentlyContinue)) {
        Log "ОШИБКА: kubectl не найден в PATH" "Red"; exit 1
    }

    # Подключение к кластеру
    $nodes = kubectl get nodes --no-headers 2>&1
    if ($LASTEXITCODE -ne 0) {
        Log "ОШИБКА: kubectl не может подключиться к кластеру" "Red"; exit 1
    }
    Log "kubectl OK — узлов: $(($nodes | Measure-Object -Line).Lines)" "Green"

    # Python
    if (-not (Get-Command $PYTHON -ErrorAction SilentlyContinue)) {
        Log "ОШИБКА: python не найден" "Red"; exit 1
    }
    Log "Python OK" "Green"

    # namespace victim-app
    $nsExists = kubectl get namespace $NAMESPACE --no-headers 2>&1
    if ($LASTEXITCODE -ne 0) {
        Log "Namespace '$NAMESPACE' не существует — создаю..." "Yellow"
        kubectl apply -f (Join-Path $ROOT "attacks\setup_victim_ns.yaml")
        Log "Ожидаю запуска подов (60 сек)..." "Yellow"
        Start-Sleep -Seconds 60
    }

    # Поды в namespace
    $pods = kubectl get pods -n $NAMESPACE --field-selector=status.phase=Running --no-headers 2>&1
    $podCount = ($pods | Where-Object { $_ -match "\S" } | Measure-Object -Line).Lines
    if ($podCount -eq 0) {
        Log "ПРЕДУПРЕЖДЕНИЕ: нет Running подов в $NAMESPACE — S5 exec storm может не дать сигналов" "Yellow"
    } else {
        Log "Подов в ${NAMESPACE}: $podCount (Running)" "Green"
    }

    Log "Все проверки пройдены. Старт через 5 секунд..." "Green"
    Start-Sleep -Seconds 5
}

# ── Запуск одного сценария ────────────────────────────────────────────────────
function Run-Scenario {
    param(
        [string]$Scenario,
        [int]$Runs = $RUNS,
        [int]$Pause = $PAUSE
    )

    Log ""
    Log "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" "DarkGray"
    Log "СЦЕНАРИЙ: $Scenario  (runs=$Runs, pause=${Pause}s)" "Yellow"
    Log "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" "DarkGray"

    $scenarioStart = Get-Date
    & $PYTHON (Join-Path $ROOT "attacks\run_attack.py") `
        --scenario $Scenario `
        --namespace $NAMESPACE `
        --runs      $Runs `
        --pause     $Pause

    if ($LASTEXITCODE -ne 0) {
        Log "ПРЕДУПРЕЖДЕНИЕ: $Scenario завершился с кодом $LASTEXITCODE" "Red"
    } else {
        $elapsed = [int]((Get-Date) - $scenarioStart).TotalMinutes
        Log "$Scenario завершён за ${elapsed} мин" "Green"
    }
}

# ── MAIN ──────────────────────────────────────────────────────────────────────
Clear-Host
Log "╔══════════════════════════════════════════════════════════╗" "Cyan"
Log "║   MIDAS — Запуск всех атак             ║" "Cyan"
Log "║   Namespace : $NAMESPACE                          ║" "Cyan"
Log "║   Сценариев : 16 (14 атак + 1 SQLi + 1 control)          ║" "Cyan"
Log "║   Всего ~9-10 часов                                     ║" "Cyan"
Log "╚══════════════════════════════════════════════════════════╝" "Cyan"
Log "Лог: $LogFile"

Check-Prerequisites

# ── Группа 1: Audit-based (тихие, короткие) ──────────────────────────────────
Log ""
Log "▶ ГРУППА 1: Audit-based атаки" "Magenta"

Run-Scenario "s2_secrets_enum"
Run-Scenario "s9_rbac_escalation"
Run-Scenario "s5_exec_storm"
Run-Scenario "s11_brute_force"

Log "Пауза 5 минут между группами (кластер остывает)..." "DarkGray"
Start-Sleep -Seconds 300

# ── Группа 2: Network-based ───────────────────────────────────────────────────
Log ""
Log "▶ ГРУППА 2: Network-based атаки" "Magenta"

Run-Scenario "s4_network_scan"
Run-Scenario "s6_lateral_move"
Run-Scenario "s10_exfiltration"

Log "Пауза 5 минут между группами..." "DarkGray"
Start-Sleep -Seconds 300

# ── Группа 3: Resource-heavy ──────────────────────────────────────────────────
Log ""
Log "▶ ГРУППА 3: Resource-heavy и прочие атаки" "Magenta"

Run-Scenario "s1_cryptominer"    -Pause $PAUSE_S1
Run-Scenario "s3_privileged_pod"
Run-Scenario "s8_http_error_storm"
Run-Scenario "s12_sql_injection"

Log "Пауза 5 минут между группами..." "DarkGray"
Start-Sleep -Seconds 300

# ── Группа 4: New scenarios (Persistence, Evasion, Discovery) ──────────────
Log ""
Log "▶ ГРУППА 4: Новые сценарии (T1053.007, T1036, T1613)" "Magenta"

Run-Scenario "s13_cronjob_persistence"
Run-Scenario "s14_masquerading"
Run-Scenario "s15_resource_discovery"

Log "Пауза 5 минут между группами..." "DarkGray"
Start-Sleep -Seconds 300

# ── Группа 5: Control (не атака) ─────────────────────────────────────────────
Log ""
Log "▶ ГРУППА 5: Control сценарий (FP measurement)" "Magenta"

Run-Scenario "s7_oom_control"

# ── Итог ──────────────────────────────────────────────────────────────────────
$totalMin = [int]((Get-Date) - $StartTime).TotalMinutes
Log ""
Log "╔══════════════════════════════════════════════════════════╗" "Cyan"
Log "║   Все атаки завершены за $totalMin мин                         ║" "Cyan"
Log "╚══════════════════════════════════════════════════════════╝" "Cyan"

# Показать итоговые метки
Log ""
Log "Метки атак:" "Yellow"
& $PYTHON (Join-Path $ROOT "attacks\run_attack.py") --show-labels

# Экспорт датасета
Log ""
Log "▶ Экспорт датасета из ClickHouse..." "Magenta"
& $PYTHON (Join-Path $ROOT "collect_dataset\export_dataset.py") --hours 168

if ($LASTEXITCODE -eq 0) {
    Log "Датасет готов: dataset\features_labeled.parquet" "Green"
} else {
    Log "Ошибка экспорта — проверь port-forward к ClickHouse (порт 9000)" "Red"
}

Log "Готово. Лог сохранён: $LogFile" "Cyan"
