"""
demo_detection.py -- Демонстрация системы обнаружения аномалий
=====================================================================

End-to-end демо: загрузка датасета -> скоринг -> применение порога -> timeline алертов.

Использует лучшую модель (Temporal Prediction) с val-калиброванным порогом (p99).
Работает на CPU без GPU.

Использование:
    python -m models.demo_detection
    python -m models.demo_detection --model attn_base --top-k 20
    python -m models.demo_detection --no-color
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import warnings

# Fix Windows console encoding for Unicode box-drawing characters
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from src.models.attention_fusion_ae import AnomalyDatasetExt, AttentionFusionAutoencoder
from src.config import (
    PROJECT_ROOT,
    PROJECT_ROOT,
    SAVE_DIR,
    ALL_FEATURES,
    N_AUDIT,
    N_LOGS,
    N_METRICS,
    N_NETWORK,
    Z_AUDIT,
    Z_LOGS,
    Z_METRICS,
    Z_NETWORK,
)
from src.models.temporal_prediction import (
    SequenceAnomalyDataset,
    TemporalPredictionAE,
    evaluate_temporal_model,
)

# ANSI-цвета

class Colors:
    """ANSI-коды для цветного вывода."""
    RESET   = "\033[0m"
    BOLD    = "\033[1m"
    DIM     = "\033[2m"
    RED     = "\033[91m"
    GREEN   = "\033[92m"
    YELLOW  = "\033[93m"
    BLUE    = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN    = "\033[96m"
    WHITE   = "\033[97m"
    BG_RED  = "\033[41m"
    BG_GREEN = "\033[42m"
    BG_YELLOW = "\033[43m"
    BG_BLUE = "\033[44m"

    @classmethod
    def disable(cls):
        """Отключить цвета (для перенаправления в файл)."""
        for attr in dir(cls):
            if attr.isupper() and not attr.startswith("_"):
                setattr(cls, attr, "")


C = Colors

SEED = 42
CLIP = 10.0
DEVICE = torch.device("cpu")

# Названия сценариев на русском
SCENARIO_NAMES = {
    "s1_cryptominer":     "Криптомайнер (T1496)",
    "s2_secrets_enum":    "Перебор секретов (T1552)",
    "s3_privileged_pod":  "Привилегированный контейнер (T1611)",
    "s4_network_scan":    "Сетевое сканирование (T1046)",
    "s5_exec_storm":      "Массовый exec (T1609)",
    "s6_lateral_move":    "Латеральное перемещение (T1210)",
    "s7_oom_control":     "OOM-атака",
    "s8_http_error_storm": "HTTP-шторм (T1190)",
    "s9_rbac_escalation": "Эскалация RBAC (T1098)",
    "s10_exfiltration":   "Эксфильтрация данных (T1041)",
    "s11_brute_force":    "Брутфорс (T1110)",
    "s12_sql_injection":  "SQL-инъекция",
}


# Вспомогательные функции

def print_header(text: str, width: int = 78):
    """Красивый заголовок."""
    print()
    print(f"{C.BOLD}{C.CYAN}{'=' * width}{C.RESET}")
    print(f"{C.BOLD}{C.CYAN}  {text}{C.RESET}")
    print(f"{C.BOLD}{C.CYAN}{'=' * width}{C.RESET}")


def print_section(text: str, width: int = 78):
    """Подзаголовок секции."""
    print()
    print(f"{C.BOLD}{C.YELLOW}{'─' * width}{C.RESET}")
    print(f"{C.BOLD}{C.YELLOW}  {text}{C.RESET}")
    print(f"{C.BOLD}{C.YELLOW}{'─' * width}{C.RESET}")


def severity_color(score: float, threshold: float) -> str:
    """Цвет по степени отклонения от порога."""
    if score < threshold:
        return C.GREEN
    ratio = score / threshold
    if ratio > 3.0:
        return C.RED
    if ratio > 2.0:
        return C.MAGENTA
    return C.YELLOW


def severity_label(score: float, threshold: float) -> str:
    """Текстовая метка severity."""
    if score < threshold:
        return f"{C.GREEN}NORMAL{C.RESET}"
    ratio = score / threshold
    if ratio > 3.0:
        return f"{C.BG_RED}{C.WHITE}{C.BOLD} HIGH {C.RESET}"
    if ratio > 2.0:
        return f"{C.BG_YELLOW}{C.BOLD} MEDIUM {C.RESET}"
    return f"{C.YELLOW} LOW  {C.RESET}"


def score_bar(score: float, max_score: float, width: int = 20) -> str:
    """Визуальная шкала скора."""
    if max_score <= 0:
        return " " * width
    filled = int(min(score / max_score, 1.0) * width)
    bar = "█" * filled + "░" * (width - filled)
    return bar


def load_data():
    """Загрузка датасета и разбиение на train/val/test."""
    data_path = os.path.join(
        str(PROJECT_ROOT),
        "dataset", "features_labeled.parquet",
    )
    if not os.path.exists(data_path):
        print(f"{C.RED}Ошибка: файл датасета не найден: {data_path}{C.RESET}")
        sys.exit(1)

    df = pd.read_parquet(data_path)
    X = df[ALL_FEATURES].values.astype(np.float32)
    y = df["label"].values.astype(np.int64)

    # Разбиение (идентично rescore_all.py / train_all.py)
    normal_idx = np.where(y == 0)[0]
    attack_idx = np.where(y == 1)[0]
    n_train = int(len(normal_idx) * 0.70)
    n_val = int(len(normal_idx) * 0.15)

    train_idx = normal_idx[:n_train]
    val_idx = normal_idx[n_train:n_train + n_val]
    test_normal_idx = normal_idx[n_train + n_val:]

    np.random.seed(SEED)
    perm_attack = np.random.permutation(attack_idx)
    test_idx = np.concatenate([test_normal_idx, perm_attack])

    # Масштабирование с сохранённым scaler
    import joblib
    scaler_path = os.path.join(SAVE_DIR, "scaler.joblib")
    if os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)
    else:
        scaler = StandardScaler()
        scaler.fit(X[train_idx])

    X[train_idx] = scaler.transform(X[train_idx])
    X[val_idx] = scaler.transform(X[val_idx])
    X[test_idx] = scaler.transform(X[test_idx])
    X = np.clip(X, -CLIP, CLIP)

    return df, X, y, train_idx, val_idx, test_idx


def build_demo_indices(df, y, test_idx, n_normal: int = 200):
    """Выбрать n_normal нормальных + ВСЕ атакующие окна из test set."""
    y_test = y[test_idx]
    test_normal_mask = y_test == 0
    test_attack_mask = y_test == 1

    # Индексы внутри test_idx
    normal_positions = np.where(test_normal_mask)[0]
    attack_positions = np.where(test_attack_mask)[0]

    # Случайная выборка нормальных окон
    rng = np.random.RandomState(SEED)
    if len(normal_positions) > n_normal:
        selected_normal = rng.choice(normal_positions, size=n_normal, replace=False)
    else:
        selected_normal = normal_positions

    # Объединение и сортировка для хронологического порядка
    demo_positions = np.concatenate([selected_normal, attack_positions])
    demo_positions.sort()

    return demo_positions


# Скоринг моделями

def score_with_temporal(df, X, y, test_idx, demo_positions):
    """Скоринг Temporal Prediction моделью."""
    model_path = os.path.join(SAVE_DIR, "temporal_prediction.pt")
    if not os.path.exists(model_path):
        return None, None, None

    n_feat = (N_AUDIT, N_LOGS, N_METRICS, N_NETWORK)
    d_attn = max(Z_AUDIT, Z_LOGS, Z_METRICS, Z_NETWORK)
    d_attn += d_attn % 2

    base = AttentionFusionAutoencoder(
        n_audit=N_AUDIT, n_logs=N_LOGS, n_metrics=N_METRICS, n_network=N_NETWORK,
        z_audit=Z_AUDIT, z_logs=Z_LOGS, z_metrics=Z_METRICS, z_network=Z_NETWORK,
        d_attn=d_attn, n_heads=2,
    )
    model = TemporalPredictionAE(base).to(DEVICE)
    state = torch.load(model_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state, strict=False)
    model.eval()

    y_test = y[test_idx]
    namespaces = df["entity_namespace"].values[test_idx]
    seq_ds = SequenceAnomalyDataset(X[test_idx], y_test, namespaces, n_feat)
    scores, labels = evaluate_temporal_model(model, seq_ds, DEVICE, batch_size=256)

    # Val-скоры для калибровки порога
    val_scores_path = os.path.join(SAVE_DIR, "scores_temporal_val.npy")
    if os.path.exists(val_scores_path):
        val_scores = np.load(val_scores_path)
    else:
        val_scores = None

    return scores, labels, val_scores


def score_with_attn_base(df, X, y, test_idx, demo_positions):
    """Скоринг Attention-MFA (base) моделью."""
    model_path = os.path.join(SAVE_DIR, "attn_ae_base.pt")
    if not os.path.exists(model_path):
        return None, None, None

    n_feat = (N_AUDIT, N_LOGS, N_METRICS, N_NETWORK)
    d_attn = max(Z_AUDIT, Z_LOGS, Z_METRICS, Z_NETWORK)
    d_attn += d_attn % 2

    model = AttentionFusionAutoencoder(
        n_audit=N_AUDIT, n_logs=N_LOGS, n_metrics=N_METRICS, n_network=N_NETWORK,
        z_audit=Z_AUDIT, z_logs=Z_LOGS, z_metrics=Z_METRICS, z_network=Z_NETWORK,
        d_attn=d_attn, n_heads=2,
    ).to(DEVICE)
    state = torch.load(model_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state, strict=False)
    model.eval()

    # Используем только демо-позиции из test set
    demo_global_idx = test_idx[demo_positions]
    X_demo = X[demo_global_idx]
    y_demo = y[demo_global_idx]

    ds = AnomalyDatasetExt(X_demo, y_demo, n_feat)
    dl = DataLoader(ds, batch_size=512, shuffle=False)

    all_scores = []
    with torch.no_grad():
        for batch in dl:
            x_a, x_l, x_m, x_n, _ = [b.to(DEVICE) for b in batch]
            r = model.anomaly_score(x_a, x_l, x_m, x_n, per_modality=True)
            all_scores.append(r["total"].cpu().numpy())

    scores = np.concatenate(all_scores)
    labels = y_demo

    # Val-скоры
    val_scores_path = os.path.join(SAVE_DIR, "scores_attn_base_val.npy")
    if os.path.exists(val_scores_path):
        val_scores = np.load(val_scores_path)
    else:
        val_scores = None

    return scores, labels, val_scores


# Вывод timeline

def print_timeline_temporal(df, test_idx, scores, labels, threshold, top_k: int = 30):
    """Вывод timeline для Temporal Prediction (пары окон)."""
    print_section("TIMELINE ОБНАРУЖЕНИЯ (Temporal Prediction)")

    y_test = y_global = df["label"].values
    scenarios_all = df["scenario"].values if "scenario" in df.columns else None
    namespaces_all = df["entity_namespace"].values
    timestamps_all = df["window_start"].values

    # Temporal Prediction работает с парами — скоры относятся к парам окон.
    # Для демо показываем все алерты + несколько нормальных для контекста.
    preds = (scores >= threshold).astype(int)
    alert_indices = np.where(preds == 1)[0]
    normal_indices = np.where(preds == 0)[0]

    # Выбираем подмножество для отображения
    rng = np.random.RandomState(42)
    if len(normal_indices) > top_k // 2:
        show_normal = rng.choice(normal_indices, size=top_k // 2, replace=False)
    else:
        show_normal = normal_indices

    if len(alert_indices) > top_k:
        show_alerts = alert_indices[:top_k]
    else:
        show_alerts = alert_indices

    show_indices = np.sort(np.concatenate([show_normal, show_alerts]))

    max_score = max(scores.max(), threshold * 1.5) if len(scores) > 0 else 1.0

    print(f"\n  {'#':>4}  {'Скор':>8}  {'Порог':>8}  {'Статус':^12}  "
          f"{'Истина':^8}  {'Визуализация':<22}")
    print(f"  {'─' * 4}  {'─' * 8}  {'─' * 8}  {'─' * 12}  {'─' * 8}  {'─' * 22}")

    n_shown = 0
    for idx in show_indices:
        if n_shown >= top_k:
            break
        score = scores[idx]
        label = labels[idx]
        is_alert = score >= threshold
        color = severity_color(score, threshold)
        status = severity_label(score, threshold)
        bar = score_bar(score, max_score)

        truth = f"{C.RED}АТАКА{C.RESET}" if label == 1 else f"{C.GREEN}норма{C.RESET}"

        print(f"  {idx:>4}  {color}{score:>8.4f}{C.RESET}  {threshold:>8.4f}  "
              f"{status}  {truth}  {color}{bar}{C.RESET}")
        n_shown += 1

    if len(show_indices) < len(scores):
        print(f"\n  {C.DIM}... показано {n_shown} из {len(scores)} пар окон{C.RESET}")


def print_timeline_attn(df, test_idx, demo_positions, scores, labels, threshold, top_k: int = 30):
    """Вывод timeline для Attention-MFA (поточечный)."""
    print_section("TIMELINE ОБНАРУЖЕНИЯ (Attention-MFA)")

    demo_global_idx = test_idx[demo_positions]
    timestamps = df["window_start"].values[demo_global_idx]
    namespaces = df["entity_namespace"].values[demo_global_idx]
    scenarios = df["scenario"].values[demo_global_idx] if "scenario" in df.columns else None

    preds = (scores >= threshold).astype(int)
    max_score = max(scores.max(), threshold * 1.5) if len(scores) > 0 else 1.0

    # Показываем сначала алерты, потом нормальные для контекста
    alert_mask = preds == 1
    normal_mask = preds == 0

    alert_indices = np.where(alert_mask)[0]
    normal_indices = np.where(normal_mask)[0]

    rng = np.random.RandomState(42)
    n_normal_show = min(len(normal_indices), top_k // 3)
    if n_normal_show > 0:
        show_normal = rng.choice(normal_indices, size=n_normal_show, replace=False)
    else:
        show_normal = np.array([], dtype=int)

    n_alert_show = min(len(alert_indices), top_k - n_normal_show)
    show_alerts = alert_indices[:n_alert_show]

    show_indices = np.sort(np.concatenate([show_normal, show_alerts]))

    print(f"\n  {'Время':<22} {'Namespace':<18} {'Скор':>8}  {'Порог':>8}  "
          f"{'Статус':^12}  {'Сценарий':<30}  {'Визуализация':<22}")
    print(f"  {'─' * 22} {'─' * 18} {'─' * 8}  {'─' * 8}  {'─' * 12}  {'─' * 30}  {'─' * 22}")

    for idx in show_indices:
        score = scores[idx]
        label = labels[idx]
        ts = str(timestamps[idx])[:19]
        ns = str(namespaces[idx])[:17]
        color = severity_color(score, threshold)
        status = severity_label(score, threshold)
        bar = score_bar(score, max_score)

        scenario_str = ""
        if scenarios is not None and label == 1:
            sc = str(scenarios[idx])
            sc_name = SCENARIO_NAMES.get(sc, sc)
            scenario_str = f"{C.RED}{sc_name}{C.RESET}"
        elif label == 1:
            scenario_str = f"{C.RED}атака{C.RESET}"

        print(f"  {C.DIM}{ts}{C.RESET} {ns:<18} {color}{score:>8.4f}{C.RESET}  "
              f"{threshold:>8.4f}  {status}  {scenario_str:<30}  {color}{bar}{C.RESET}")


# Сводная статистика

def print_summary(scores, labels, threshold, model_name: str):
    """Печать сводной статистики."""
    print_section(f"СВОДНАЯ СТАТИСТИКА ({model_name})")

    preds = (scores >= threshold).astype(int)
    n_total = len(scores)
    n_attacks = int((labels == 1).sum())
    n_normal = int((labels == 0).sum())

    tp = int(((preds == 1) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())

    recall = tp / n_attacks if n_attacks > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    fpr = fp / n_normal if n_normal > 0 else 0.0

    mean_normal = float(scores[labels == 0].mean()) if n_normal > 0 else 0.0
    mean_attack = float(scores[labels == 1].mean()) if n_attacks > 0 else 0.0
    std_normal = float(scores[labels == 0].std()) if n_normal > 0 else 0.0
    std_attack = float(scores[labels == 1].std()) if n_attacks > 0 else 0.0

    # FP в день (1-min окна)
    fp_per_day = fpr * 24 * 60

    print(f"""
  {C.BOLD}Обработано окон:{C.RESET}       {n_total:>8,}
  {C.BOLD}Нормальных окон:{C.RESET}       {n_normal:>8,}
  {C.BOLD}Атакующих окон:{C.RESET}        {n_attacks:>8,}

  {C.BOLD}Порог (val p99):{C.RESET}       {threshold:>8.4f}

  {C.BOLD}{C.GREEN}True Positives:{C.RESET}        {tp:>8,}   (атаки, обнаружены)
  {C.BOLD}{C.RED}False Positives:{C.RESET}       {fp:>8,}   (норма, ложная тревога)
  {C.BOLD}{C.RED}False Negatives:{C.RESET}       {fn:>8,}   (атаки, пропущены)
  {C.BOLD}{C.GREEN}True Negatives:{C.RESET}        {tn:>8,}   (норма, корректно)

  {C.BOLD}Recall (обнаружено атак):{C.RESET}  {C.CYAN}{recall:>7.1%}{C.RESET}   ({tp}/{n_attacks})
  {C.BOLD}Precision:{C.RESET}               {C.CYAN}{precision:>7.1%}{C.RESET}
  {C.BOLD}F1-score:{C.RESET}                {C.CYAN}{f1:>7.4f}{C.RESET}
  {C.BOLD}FPR:{C.RESET}                     {C.CYAN}{fpr:>7.4%}{C.RESET}
  {C.BOLD}FP/день (est.):{C.RESET}          {C.CYAN}{fp_per_day:>7.1f}{C.RESET}""")

    print_section("РАСПРЕДЕЛЕНИЕ СКОРОВ")
    print(f"""
  {C.BOLD}Нормальные окна:{C.RESET}
    Средний скор:    {C.GREEN}{mean_normal:.4f}{C.RESET}  +/- {std_normal:.4f}
    Мин / Макс:      {scores[labels == 0].min():.4f} / {scores[labels == 0].max():.4f}

  {C.BOLD}Атакующие окна:{C.RESET}
    Средний скор:    {C.RED}{mean_attack:.4f}{C.RESET}  +/- {std_attack:.4f}
    Мин / Макс:      {scores[labels == 1].min():.4f} / {scores[labels == 1].max():.4f}

  {C.BOLD}Разделимость:{C.RESET}           {C.CYAN}{(mean_attack - mean_normal) / (std_normal + 1e-8):.2f} sigma{C.RESET}""")


def print_per_scenario(scores, labels, threshold, df, test_idx, demo_positions=None, is_temporal=False):
    """Детекция по сценариям."""
    if "scenario" not in df.columns:
        return

    print_section("ДЕТЕКЦИЯ ПО СЦЕНАРИЯМ")

    if is_temporal:
        # Для temporal модели: скоры — это пары, нет прямой привязки к demo_positions.
        # Используем per_scenario_recall из сохранённых скоров всего test set.
        y_test = labels
        preds = (scores >= threshold).astype(int)
        # Нет прямой scenario информации для пар — выводим общие цифры
        print(f"\n  {C.DIM}(Temporal Prediction работает с парами окон — ")
        print(f"   посценарный recall доступен в evaluation_summary_v3.csv){C.RESET}")
        return

    demo_global_idx = test_idx[demo_positions]
    scenarios = df["scenario"].values[demo_global_idx]

    preds = (scores >= threshold).astype(int)

    scenario_names_unique = sorted(set(s for s in np.unique(scenarios) if s and s != ""))

    print(f"\n  {'Сценарий':<28} {'Всего':>6} {'Обнар.':>7} {'Recall':>8} {'Статус':<10}")
    print(f"  {'─' * 28} {'─' * 6} {'─' * 7} {'─' * 8} {'─' * 10}")

    total_attacks = 0
    total_detected = 0

    for sc in scenario_names_unique:
        mask = scenarios == sc
        n = int(mask.sum())
        detected = int(preds[mask].sum())
        recall = detected / n if n > 0 else 0.0

        total_attacks += n
        total_detected += detected

        sc_display = SCENARIO_NAMES.get(sc, sc)[:27]

        if recall >= 0.9:
            status = f"{C.GREEN}OK{C.RESET}"
            rc = C.GREEN
        elif recall >= 0.5:
            status = f"{C.YELLOW}PARTIAL{C.RESET}"
            rc = C.YELLOW
        else:
            status = f"{C.RED}LOW{C.RESET}"
            rc = C.RED

        bar_w = int(recall * 15)
        bar = f"{rc}{'█' * bar_w}{'░' * (15 - bar_w)}{C.RESET}"

        print(f"  {sc_display:<28} {n:>6} {detected:>7} {rc}{recall:>7.1%}{C.RESET}  {bar}")

    print(f"  {'─' * 28} {'─' * 6} {'─' * 7} {'─' * 8}")
    total_recall = total_detected / total_attacks if total_attacks > 0 else 0.0
    print(f"  {C.BOLD}{'ИТОГО':<28}{C.RESET} {total_attacks:>6} {total_detected:>7} "
          f"{C.CYAN}{total_recall:>7.1%}{C.RESET}")


# Главная функция

def main():
    parser = argparse.ArgumentParser(
        description="Демонстрация системы обнаружения аномалий в Kubernetes-кластере",
    )
    parser.add_argument(
        "--model", choices=["temporal", "attn_base"], default="temporal",
        help="Модель для скоринга (default: temporal)",
    )
    parser.add_argument(
        "--n-normal", type=int, default=200,
        help="Количество нормальных окон в демо (default: 200)",
    )
    parser.add_argument(
        "--top-k", type=int, default=30,
        help="Количество окон в timeline (default: 30)",
    )
    parser.add_argument(
        "--no-color", action="store_true",
        help="Отключить цветной вывод",
    )
    parser.add_argument(
        "--percentile", type=float, default=99.0,
        help="Перцентиль для val-калиброванного порога (default: 99)",
    )
    args = parser.parse_args()

    if args.no_color:
        Colors.disable()

    # Загрузка
    print_header("ДЕМОНСТРАЦИЯ СИСТЕМЫ ОБНАРУЖЕНИЯ АНОМАЛИЙ")
    print(f"\n  {C.BOLD}Модель:{C.RESET}       {args.model}")
    print(f"  {C.BOLD}Устройство:{C.RESET}   {DEVICE}")
    print(f"  {C.BOLD}Перцентиль:{C.RESET}   p{args.percentile:.0f}")

    print(f"\n  {C.DIM}Загрузка датасета...{C.RESET}")
    df, X, y, train_idx, val_idx, test_idx = load_data()

    n_total = len(df)
    n_attacks_total = int((y == 1).sum())
    n_test = len(test_idx)
    n_test_attacks = int((y[test_idx] == 1).sum())

    print(f"  {C.GREEN}Загружено: {n_total:,} окон, {n_attacks_total:,} атак{C.RESET}")
    print(f"  {C.GREEN}Test set:  {n_test:,} окон, {n_test_attacks:,} атак{C.RESET}")

    # Scenarios
    if "scenario" in df.columns:
        attack_mask = y[test_idx] == 1
        scenarios_test = df["scenario"].values[test_idx][attack_mask]
        unique_scenarios = sorted(set(s for s in np.unique(scenarios_test) if s and s != ""))
        print(f"  {C.GREEN}Сценарии:  {len(unique_scenarios)} типов атак{C.RESET}")

    demo_positions = build_demo_indices(df, y, test_idx, n_normal=args.n_normal)
    n_demo_normal = int((y[test_idx[demo_positions]] == 0).sum())
    n_demo_attack = int((y[test_idx[demo_positions]] == 1).sum())
    print(f"\n  {C.BOLD}Демо-выборка:{C.RESET} {len(demo_positions)} окон "
          f"({n_demo_normal} нормальных + {n_demo_attack} атак)")

    # Скоринг
    print_section("ЗАГРУЗКА МОДЕЛИ И СКОРИНГ")

    if args.model == "temporal":
        print(f"  {C.DIM}Загрузка Temporal Prediction...{C.RESET}")
        scores, labels, val_scores = score_with_temporal(df, X, y, test_idx, demo_positions)
        model_display = "Temporal Prediction"

        if scores is None:
            print(f"  {C.RED}Модель temporal_prediction.pt не найдена.{C.RESET}")
            print(f"  {C.YELLOW}Переключение на Attention-MFA (base)...{C.RESET}")
            args.model = "attn_base"

    if args.model == "attn_base":
        print(f"  {C.DIM}Загрузка Attention-MFA (base)...{C.RESET}")
        scores, labels, val_scores = score_with_attn_base(df, X, y, test_idx, demo_positions)
        model_display = "Attention-MFA (base)"

        if scores is None:
            print(f"  {C.RED}Модель attn_ae_base.pt не найдена в {SAVE_DIR}{C.RESET}")
            sys.exit(1)

    # Порог
    if val_scores is not None:
        threshold = float(np.percentile(val_scores, args.percentile))
        print(f"  {C.GREEN}Val-калиброванный порог (p{args.percentile:.0f}): {threshold:.4f}{C.RESET}")
    else:
        # Fallback: p99 нормальных скоров из текущих данных
        normal_scores = scores[labels == 0]
        threshold = float(np.percentile(normal_scores, args.percentile))
        print(f"  {C.YELLOW}Fallback порог (p{args.percentile:.0f} test normal): {threshold:.4f}{C.RESET}")

    print(f"  {C.GREEN}Скоринг завершён: {len(scores):,} окон{C.RESET}")
    print(f"  {C.GREEN}Алертов: {(scores >= threshold).sum():,} / {len(scores):,}{C.RESET}")

    # Timeline
    if args.model == "temporal":
        print_timeline_temporal(df, test_idx, scores, labels, threshold, top_k=args.top_k)
    else:
        print_timeline_attn(df, test_idx, demo_positions, scores, labels, threshold, top_k=args.top_k)

    # Статистика
    print_summary(scores, labels, threshold, model_display)

    # Per-scenario
    is_temporal = args.model == "temporal"
    print_per_scenario(
        scores, labels, threshold, df, test_idx,
        demo_positions=demo_positions,
        is_temporal=is_temporal,
    )

    # Финал
    print_header("ДЕМОНСТРАЦИЯ ЗАВЕРШЕНА")
    print(f"\n  {C.BOLD}Модель:{C.RESET}     {model_display}")
    print(f"  {C.BOLD}Порог:{C.RESET}      {threshold:.4f} (val p{args.percentile:.0f})")

    n_alerts = int((scores >= threshold).sum())
    n_tp = int(((scores >= threshold) & (labels == 1)).sum())
    n_fp = int(((scores >= threshold) & (labels == 0)).sum())

    print(f"  {C.BOLD}Алерты:{C.RESET}     {n_alerts} ({n_tp} TP + {n_fp} FP)")

    recall = n_tp / int((labels == 1).sum()) if (labels == 1).sum() > 0 else 0
    print(f"  {C.BOLD}Recall:{C.RESET}     {recall:.1%}")
    print()


if __name__ == "__main__":
    main()
