# MIDAS — Руководство по обучению

## Содержание

1. [Требования](#требования)
2. [Проверка среды](#проверка-среды)
3. [GPU vs CPU](#gpu-vs-cpu)
4. [Полный pipeline](#полный-pipeline)
5. [Описание ноутбуков](#описание-ноутбуков)
6. [Описание моделей](#описание-моделей)
7. [Структура сохранённых файлов](#структура-сохранённых-файлов)
8. [Частые проблемы](#частые-проблемы)

---

## Требования

```
Python 3.10+
torch >= 2.0
pandas, numpy, scikit-learn, matplotlib
joblib, jupyter, nbconvert
```

Установка:
```bash
cd <project-root>
python -m venv venv
source venv/Scripts/activate        # Windows
# source venv/bin/activate          # Linux/Mac
pip install -r requirements.txt
```

---

## Проверка среды

```bash
cd <project-root>
source venv/Scripts/activate

# Проверка импортов
python -c "
from models.fusion_autoencoder import MultimodalFusionAutoencoder, MultimodalFusionAutoencoderV2
from models.temporal_fusion_ae import TemporalFusionAutoencoder, TemporalAnomalyDataset
from models.config import ALL_FEATURES, N_AUDIT, N_LOGS, N_METRICS, N_NETWORK
print('Models:', MultimodalFusionAutoencoder().count_parameters(), 'params (v1)')
print('Models:', MultimodalFusionAutoencoderV2().count_parameters(), 'params (v2)')
print('Models:', TemporalFusionAutoencoder().count_parameters(), 'params (TMFA)')
print('Features:', len(ALL_FEATURES), '= 61 OK')
print('All imports OK')
"

# Smoke test моделей (forward pass + loss check)
PYTHONPATH=. python models/fusion_autoencoder.py
PYTHONPATH=. python models/temporal_fusion_ae.py

# Проверка датасета
python -c "
import pandas as pd
df = pd.read_parquet('dataset/features_labeled.parquet')
print(f'Dataset: {len(df):,} rows, {df.label.sum()} attacks')
"
```

Ожидаемый вывод:
```
Models: 7649 params (v1)
Models: 25765 params (v2)
Models: 34581 params (TMFA)
Features: 61 = 61 OK
All imports OK
```

---

## GPU vs CPU

Код автоматически выбирает устройство:
```python
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

**Текущее состояние**: обучение проводилось на **CPU** (CUDA недоступен на машине разработки).

Чтобы использовать GPU:
1. Установить CUDA-совместимый PyTorch:
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
   ```
2. Проверить:
   ```bash
   python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```
3. Перезапустить ноутбуки — GPU подхватится автоматически.

**Ориентировочное время обучения**:
| Модель | CPU | GPU (RTX 3060) |
|--------|-----|---------|
| MFA v1 (60 эпох) | ~10 мин | ~1 мин |
| MFA v2 (80 эпох) | ~15 мин | ~2 мин |
| TMFA (80 эпох) | ~25 мин | ~4 мин |
| Ablation (7 моделей) | ~30 мин | ~5 мин |

---

## Полный pipeline

> Выполнять в порядке 01 → 05. Каждый ноутбук зависит от предыдущего.

```bash
cd <project-root>
source venv/Scripts/activate
export PYTHONPATH=$(pwd)   # Linux/Mac
# $env:PYTHONPATH = (Get-Location).Path   # PowerShell

# 1. EDA — анализ датасета (5 мин)
jupyter nbconvert --to notebook --execute  --ExecutePreprocessor.timeout=300  --output 01_eda_executed.ipynb  notebooks/01_eda.ipynb

# 2. Baselines — Isolation Forest + One-Class SVM (5-10 мин)
jupyter nbconvert --to notebook --execute  --ExecutePreprocessor.timeout=600  --output 02_train_baseline_executed.ipynb  notebooks/02_train_baseline.ipynb

# 3. MFA v1 + MFA v2 + TMFA training (30-60 мин CPU / 5-10 мин GPU)
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=1200 --output 03_train_fusion_ae_executed.ipynb notebooks/03_train_fusion_ae.ipynb

# 4. Evaluation — все метрики, все модели (3-5 мин)
jupyter nbconvert --to notebook --execute  --ExecutePreprocessor.timeout=600  --output 04_evaluation_executed.ipynb notebooks/04_evaluation.ipynb

# 5. Ablation study (20-30 мин CPU)
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=900 --output 05_ablation_study_executed.ipynb notebooks/05_ablation_study.ipynb
```

---

## Описание ноутбуков

### `01_eda.ipynb` — Exploratory Data Analysis
- Распределение классов, временной ряд
- Per-scenario сигналы (боксплоты)
- Z-score heatmap: что детектируется
- **Вывод**: 53/61 признак статистически значимы, L2 centroid distance = 4.95

### `02_train_baseline.ipynb` — Baseline Models
- Isolation Forest (n_estimators=200, contamination=0.01)
- One-Class SVM (nu=0.01, rbf, gamma='scale')
- Сохраняет: `iforest.pkl`, `ocsvm.pkl`, `scaler.pkl`
- **Результат**: IF PR-AUC=0.575, SVM PR-AUC=0.669

### `03_train_fusion_ae.ipynb` — MFA Training
**Секции 1-10**: MFA v1 (оригинальная лёгкая архитектура)
- Encoder: A(18→32→8), L(8→8→4), M(22→32→16), N(13→16→8)
- Loss: MSE, weights=(1,2,1,2), 60 эпох, early stopping 10
- **Результат**: PR-AUC=0.755

**Секция 11-12**: MFA v2 (углублённая + Huber)
- Encoder: A(18→64→32→8), L(8→16→8→4), M(22→64→32→16), N(13→32→16→8)
- Fusion MLP: 36→64→36 (cross-modal взаимодействия)
- Loss: Huber(delta=1.0), 80 эпох, early stopping 12
- **Ожидаемый результат**: PR-AUC ≥ 0.78

**Секция 12-13**: TMFA (Temporal MFA)
- LSTM(D_m→D_m) per modality, T=5 окон последовательно
- Per-namespace sequences (без cross-namespace leakage)
- Реконструирует последнее окно x[T]
- Loss: Huber, 80 эпох
- **Ожидаемый результат**: PR-AUC ≥ 0.80, s5 recall 49%→70%+

### `04_evaluation.ipynb` — Full Evaluation
- ROC / PR curves для всех моделей
- Confusion matrices
- Per-scenario recall heatmap
- **Секция 8**: F1-optimal threshold (честная оценка, показывает реальное превосходство MFA)
- **Секция 9**: Recall@FPR=1% (security-relevant metric)
- **Секция 9**: Сравнение IF / SVM / MFA v1 / MFA v2 / TMFA
- Сохраняет: `evaluation_summary.csv`, `fig_11-14_*.png`

### `05_ablation_study.ipynb` — Ablation Study
Доказывает, что 4-modal fusion > любой subset:
- 4 unimodal AE: Audit-only, Logs-only, Metrics-only, Network-only
- 3 bimodal AE: A+M, A+N, M+N
- Full MFA v1 (загрузка весов из nb03)
- TMFA (загрузка весов из nb03)
- PR-AUC + F1-optimal + Recall@FPR=1% для каждого варианта
- Сохраняет: `ablation_results.csv`, `fig_15_ablation_study.png`

---

## Описание моделей

### Выбор модели для инференса

```python
import torch, numpy as np, joblib
from models.fusion_autoencoder import MultimodalFusionAutoencoderV2
from models.config import ALL_FEATURES, N_AUDIT, N_LOGS, N_METRICS, N_NETWORK

# Загрузка
scaler = joblib.load("models/saved/scaler.pkl")
model  = MultimodalFusionAutoencoderV2()
model.load_state_dict(torch.load("models/saved/mfa_v2_best.pt", map_location="cpu"))
model.eval()

# Пороги (выбрать один):
thr_95pct  = float(np.load("models/saved/mfa_threshold.npy"))   # 95th pct на val_normal

# Инференс
X_new = ...  # (N, 61) numpy array из features_labeled.parquet
X_sc  = np.clip(scaler.transform(X_new.astype("float32")), -10, 10)
t     = torch.tensor(X_sc, dtype=torch.float32)
a, l  = N_AUDIT, N_AUDIT + N_LOGS
m     = l + N_METRICS

scores = model.anomaly_score(t[:, :a], t[:, a:l], t[:, l:m], t[:, m:]).numpy()
preds  = (scores > thr_95pct).astype(int)
```

### Per-modality anomaly score (для диагностики)

```python
score_dict = model.anomaly_score(x_a, x_l, x_m, x_n, per_modality=True)
# score_dict["audit"]   — (N,) вклад Audit модальности
# score_dict["logs"]    — (N,) вклад Logs
# score_dict["metrics"] — (N,) вклад Metrics
# score_dict["network"] — (N,) вклад Network
# score_dict["total"]   — (N,) сумма = итоговый аномальный скор
```

---

## Структура сохранённых файлов

```
models/saved/
├── scaler.pkl              # StandardScaler, fit на train_normal (для X_train)
├── iforest.pkl             # Isolation Forest baseline
├── ocsvm.pkl               # One-Class SVM baseline
├── mfa_best.pt             # MFA v1 веса (torch state_dict)
├── mfa_v2_best.pt          # MFA v2 веса
├── tmfa_best.pt            # TMFA веса
├── mfa_threshold.npy       # float scalar: 95pct threshold на val_normal (MFA v1)
├── scores_mfa_test.npy     # (N_test,) float: anomaly scores MFA v1 на тестовой выборке
├── scores_mfa_v2_test.npy  # (N_test,) float: anomaly scores MFA v2
├── scores_tmfa_test.npy    # (N_test_seq,) float: TMFA scores (N может отличаться!)
├── y_test.npy              # (N_test,) int: ground truth для MFA v1/v2
├── y_test_tmfa.npy         # (N_test_seq,) int: ground truth для TMFA (другой размер)
├── evaluation_summary.csv  # Итоговая таблица метрик (после nb04)
└── ablation_results.csv    # Ablation study результаты (после nb05)
```

> ⚠️ `y_test_tmfa.npy` имеет другой размер, чем `y_test.npy` из-за per-namespace sequence building. Не перепутывать при сравнении.

---

## Частые проблемы

### `ModuleNotFoundError: No module named 'models'`
```bash
export PYTHONPATH=$PROJECT_ROOT
# или запускать: PYTHONPATH=. jupyter notebook
```

### Ноутбук падает на секции TMFA: `ValueError: No sequences built`
- Датасет может не иметь достаточно непрерывных окон в train/val namespace
- Проверить: `df.groupby('entity_namespace').size().sort_values()`
- Если пространство имён имеет < 5 последовательных окон — он пропускается

### Обучение очень долгое
- Без GPU на MFA + TMFA ожидается 30-60 минут
- Для ускорения: уменьшить `N_EPOCHS_V2=40, N_EPOCHS_T=40`
- Для production: перенести на машину с GPU

### `scores_tmfa_test.npy` не найден в nb04/nb05
- Сначала надо выполнить nb03 до конца (секция 12)
- nb04 и nb05 корректно обрабатывают отсутствие файла через `os.path.exists()`
