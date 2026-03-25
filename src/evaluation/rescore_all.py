"""
rescore_all.py -- Recompute anomaly scores on updated dataset
====================================================================

Loads saved model weights and re-scores the updated test split
WITHOUT retraining. Use this after dataset changes (new attacks, etc.)

Outputs:
  - saved/scores_*_test.npy (overwritten)
  - saved/y_test_v2.npy (overwritten)
  - saved/y_test_temporal.npy (overwritten)
  - saved/evaluation_summary_v3.csv (overwritten)
"""
from __future__ import annotations

import os
import warnings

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
from src.models.early_fusion_ae import EarlyFusionAutoencoder
from src.evaluation.metrics_utils import compute_metrics
from src.models.temporal_prediction import SequenceAnomalyDataset, TemporalPredictionAE, evaluate_temporal_model
from src.models.usad import USAD

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLIP = 10.0
SEED = 42


def evaluate_model(model_name, scores, y_test, val_normal_scores=None):
    """Evaluate model using canonical metrics (both oracle and val-calibrated F1)."""
    m = compute_metrics(y_test, scores, model_name, val_normal_scores=val_normal_scores)
    f1_val_str = f"  F1val={m.get('f1_val', 0):.4f}" if val_normal_scores is not None else ""
    print(f"  {model_name:40s} PR-AUC={m['pr_auc']:.4f}  F1={m['f1_opt']:.4f}{f1_val_str}  "
          f"P={m['p_opt']:.4f}  R={m['r_opt']:.4f}  Rec@FPR1%={m['rec_fpr1']:.4f}")
    return m


def main():
    print("=" * 70)
    print("RESCORE ALL MODELS ON UPDATED DATASET")
    print("=" * 70)

    # Load updated dataset
    data_path = os.path.join(
        str(PROJECT_ROOT),
        "dataset", "features_labeled.parquet",
    )
    df = pd.read_parquet(data_path)
    X = df[ALL_FEATURES].values.astype(np.float32)
    y = df["label"].values.astype(np.int64)

    print(f"Loaded {len(df)} rows, {(y == 1).sum()} attacks")
    print(f"Scenarios: {df[df.label==1].scenario.value_counts().to_dict()}")

    # Split (same as train_all.py)
    normal_idx = np.where(y == 0)[0]
    attack_idx = np.where(y == 1)[0]
    n_train = int(len(normal_idx) * 0.70)
    n_val = int(len(normal_idx) * 0.15)
    train_idx = normal_idx[:n_train]
    val_idx = normal_idx[n_train:n_train + n_val]
    test_normal_idx = normal_idx[n_train + n_val:]

    np.random.seed(SEED)
    perm_attack = np.random.permutation(attack_idx)
    # ALL attacks go to test (unsupervised models don't use attack labels)
    test_idx = np.concatenate([test_normal_idx, perm_attack])

    # Scale using SAVED scaler from training (critical for consistency!)
    import joblib
    scaler_path = os.path.join(SAVE_DIR, "scaler.joblib")
    if os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)
        print(f"Loaded saved scaler from {scaler_path}")
    else:
        print("WARNING: No saved scaler found, fitting new one (results may differ)")
        scaler = StandardScaler()
        scaler.fit(X[train_idx])

    X[train_idx] = scaler.transform(X[train_idx])
    X[val_idx] = scaler.transform(X[val_idx])
    X[test_idx] = scaler.transform(X[test_idx])
    X = np.clip(X, -CLIP, CLIP)

    y_test = y[test_idx]
    y_val = y[val_idx]  # should be all zeros (pure normal)
    print(f"Test set: {len(test_idx)} samples ({(y_test == 1).sum()} attacks)")
    print(f"Val set: {len(val_idx)} samples (all normal)")

    # Save updated test labels
    np.save(os.path.join(SAVE_DIR, "y_test_v2.npy"), y_test)
    print(f"Saved y_test_v2.npy ({len(y_test)} samples)")

    results = []
    n_feat = (N_AUDIT, N_LOGS, N_METRICS, N_NETWORK)
    d_attn = max(Z_AUDIT, Z_LOGS, Z_METRICS, Z_NETWORK)
    d_attn += d_attn % 2

    # 1. Attention-MFA (base)
    model_path = os.path.join(SAVE_DIR, "attn_ae_base.pt")
    if os.path.exists(model_path):
        print("\n--- Attention-MFA (base) ---")
        model = AttentionFusionAutoencoder(
            n_audit=N_AUDIT, n_logs=N_LOGS, n_metrics=N_METRICS, n_network=N_NETWORK,
            z_audit=Z_AUDIT, z_logs=Z_LOGS, z_metrics=Z_METRICS, z_network=Z_NETWORK,
            d_attn=d_attn, n_heads=2,
        ).to(DEVICE)
        state = torch.load(model_path, map_location=DEVICE, weights_only=True)
        model.load_state_dict(state, strict=False)
        model.eval()

        ds = AnomalyDatasetExt(X[test_idx], y_test, n_feat)
        dl = DataLoader(ds, batch_size=1024, shuffle=False)
        all_scores, all_attn = [], []
        with torch.no_grad():
            for batch in dl:
                x_a, x_l, x_m, x_n, _ = [b.to(DEVICE) for b in batch]
                r = model.anomaly_score(x_a, x_l, x_m, x_n, per_modality=True)
                all_scores.append(r["total"].cpu().numpy())
                all_attn.append(r["attn_weights"].cpu().numpy())

        scores = np.concatenate(all_scores)
        attn_w = np.concatenate(all_attn)
        np.save(os.path.join(SAVE_DIR, "scores_attn_base_test.npy"), scores)
        np.save(os.path.join(SAVE_DIR, "attn_weights_base_test.npy"), attn_w)

        # Score validation set for val-calibrated threshold
        val_ds = AnomalyDatasetExt(X[val_idx], np.zeros(len(val_idx)), n_feat)
        val_dl = DataLoader(val_ds, batch_size=1024, shuffle=False)
        val_scores_list = []
        with torch.no_grad():
            for batch in val_dl:
                x_a, x_l, x_m, x_n, _ = [b.to(DEVICE) for b in batch]
                r = model.anomaly_score(x_a, x_l, x_m, x_n, per_modality=True)
                val_scores_list.append(r["total"].cpu().numpy())
        val_normal_scores_base = np.concatenate(val_scores_list)
        np.save(os.path.join(SAVE_DIR, "scores_attn_base_val.npy"), val_normal_scores_base)
        results.append(evaluate_model("Attention-MFA (base, sum)", scores, y_test, val_normal_scores_base))

        # Calibrate thresholds on val data for MAX-NORM
        model.calibrate_thresholds(val_dl, device=DEVICE, percentile=95.0)

        # MAX-NORM
        if hasattr(model, 'anomaly_score_adaptive'):
            all_mn, all_mn_val = [], []
            with torch.no_grad():
                for batch in dl:
                    x_a, x_l, x_m, x_n, _ = [b.to(DEVICE) for b in batch]
                    r = model.anomaly_score_adaptive(x_a, x_l, x_m, x_n, per_modality=True)
                    all_mn.append(r["max_norm"].cpu().numpy())
                for batch in val_dl:
                    x_a, x_l, x_m, x_n, _ = [b.to(DEVICE) for b in batch]
                    r = model.anomaly_score_adaptive(x_a, x_l, x_m, x_n, per_modality=True)
                    all_mn_val.append(r["max_norm"].cpu().numpy())
            mn_scores = np.concatenate(all_mn)
            mn_val_scores = np.concatenate(all_mn_val)
            np.save(os.path.join(SAVE_DIR, "scores_attn_maxnorm_test.npy"), mn_scores)
            np.save(os.path.join(SAVE_DIR, "scores_attn_maxnorm_val.npy"), mn_val_scores)
            results.append(evaluate_model("Attention-MFA (base, MAX-NORM)", mn_scores, y_test, mn_val_scores))

    # 2. DeepSAD
    deepsad_path = os.path.join(SAVE_DIR, "attn_ae_deepsad.pt")
    if os.path.exists(deepsad_path):
        print("\n--- DeepSAD ---")
        model_ds = AttentionFusionAutoencoder(
            n_audit=N_AUDIT, n_logs=N_LOGS, n_metrics=N_METRICS, n_network=N_NETWORK,
            z_audit=Z_AUDIT, z_logs=Z_LOGS, z_metrics=Z_METRICS, z_network=Z_NETWORK,
            d_attn=d_attn, n_heads=2,
        ).to(DEVICE)
        state = torch.load(deepsad_path, map_location=DEVICE, weights_only=True)
        model_ds.load_state_dict(state, strict=False)
        model_ds.eval()
        model_ds.calibrate_thresholds(val_dl, device=DEVICE, percentile=95.0)

        all_mn_ds, all_mn_ds_val = [], []
        with torch.no_grad():
            for batch in dl:
                x_a, x_l, x_m, x_n, _ = [b.to(DEVICE) for b in batch]
                r = model_ds.anomaly_score_adaptive(x_a, x_l, x_m, x_n, per_modality=True)
                all_mn_ds.append(r["max_norm"].cpu().numpy())
            for batch in val_dl:
                x_a, x_l, x_m, x_n, _ = [b.to(DEVICE) for b in batch]
                r = model_ds.anomaly_score_adaptive(x_a, x_l, x_m, x_n, per_modality=True)
                all_mn_ds_val.append(r["max_norm"].cpu().numpy())
        scores_ds = np.concatenate(all_mn_ds)
        val_scores_ds = np.concatenate(all_mn_ds_val)
        np.save(os.path.join(SAVE_DIR, "scores_deepsad_maxnorm_test.npy"), scores_ds)
        np.save(os.path.join(SAVE_DIR, "scores_deepsad_maxnorm_val.npy"), val_scores_ds)
        results.append(evaluate_model("DeepSAD (MAX-NORM)", scores_ds, y_test, val_scores_ds))

    # 3. USAD (base)
    usad_path = os.path.join(SAVE_DIR, "usad_base.pt")
    if os.path.exists(usad_path):
        print("\n--- USAD (base) ---")
        input_dim = sum(n_feat)
        model_usad = USAD(input_dim=input_dim).to(DEVICE)
        state = torch.load(usad_path, map_location=DEVICE, weights_only=True)
        model_usad.load_state_dict(state)
        model_usad.eval()

        X_test_t = torch.tensor(X[test_idx], dtype=torch.float32)
        X_val_t = torch.tensor(X[val_idx], dtype=torch.float32)
        usad_dl = DataLoader(X_test_t, batch_size=1024, shuffle=False)
        usad_val_dl = DataLoader(X_val_t, batch_size=1024, shuffle=False)
        all_usad, all_usad_val = [], []
        with torch.no_grad():
            for batch in usad_dl:
                s = model_usad.anomaly_score(batch.to(DEVICE))
                all_usad.append(s.cpu().numpy())
            for batch in usad_val_dl:
                s = model_usad.anomaly_score(batch.to(DEVICE))
                all_usad_val.append(s.cpu().numpy())
        scores_usad = np.concatenate(all_usad)
        val_scores_usad = np.concatenate(all_usad_val)
        np.save(os.path.join(SAVE_DIR, "scores_usad_base_test.npy"), scores_usad)
        np.save(os.path.join(SAVE_DIR, "scores_usad_base_val.npy"), val_scores_usad)
        results.append(evaluate_model("USAD (base)", scores_usad, y_test, val_scores_usad))

    # 4. Early Fusion AE
    ef_path = os.path.join(SAVE_DIR, "early_fusion_base.pt")
    if os.path.exists(ef_path):
        print("\n--- Early Fusion AE ---")
        model_ef = EarlyFusionAutoencoder(n_features=input_dim).to(DEVICE)
        state = torch.load(ef_path, map_location=DEVICE, weights_only=True)
        model_ef.load_state_dict(state)
        model_ef.eval()

        all_ef, all_ef_val = [], []
        with torch.no_grad():
            for batch in usad_dl:
                s = model_ef.anomaly_score(batch.to(DEVICE))
                all_ef.append(s.cpu().numpy())
            for batch in usad_val_dl:
                s = model_ef.anomaly_score(batch.to(DEVICE))
                all_ef_val.append(s.cpu().numpy())
        scores_ef = np.concatenate(all_ef)
        val_scores_ef = np.concatenate(all_ef_val)
        np.save(os.path.join(SAVE_DIR, "scores_early_fusion_test.npy"), scores_ef)
        np.save(os.path.join(SAVE_DIR, "scores_early_fusion_val.npy"), val_scores_ef)
        results.append(evaluate_model("Early Fusion AE (base)", scores_ef, y_test, val_scores_ef))

    # 5. AnomalyTransformer
    at_path = os.path.join(SAVE_DIR, "anomaly_transformer.pt")
    if os.path.exists(at_path):
        print("\n--- AnomalyTransformer ---")
        from src.models.anomaly_transformer import AnomalyTransformer
        model_at = AnomalyTransformer(n_features=input_dim).to(DEVICE)
        state = torch.load(at_path, map_location=DEVICE, weights_only=True)
        model_at.load_state_dict(state)
        model_at.eval()

        all_at, all_at_val = [], []
        with torch.no_grad():
            for batch in usad_dl:
                s = model_at.anomaly_score_pointwise(batch.to(DEVICE))
                all_at.append(s.cpu().numpy())
            for batch in usad_val_dl:
                s = model_at.anomaly_score_pointwise(batch.to(DEVICE))
                all_at_val.append(s.cpu().numpy())
        scores_at = np.concatenate(all_at)
        val_scores_at = np.concatenate(all_at_val)
        np.save(os.path.join(SAVE_DIR, "scores_anomaly_transformer_test.npy"), scores_at)
        np.save(os.path.join(SAVE_DIR, "scores_anomaly_transformer_val.npy"), val_scores_at)
        results.append(evaluate_model("AnomalyTransformer", scores_at, y_test, val_scores_at))

    # 6. Temporal Prediction
    temp_path = os.path.join(SAVE_DIR, "temporal_prediction.pt")
    if os.path.exists(temp_path):
        print("\n--- Temporal Prediction ---")
        base_for_temp = AttentionFusionAutoencoder(
            n_audit=N_AUDIT, n_logs=N_LOGS, n_metrics=N_METRICS, n_network=N_NETWORK,
            z_audit=Z_AUDIT, z_logs=Z_LOGS, z_metrics=Z_METRICS, z_network=Z_NETWORK,
            d_attn=d_attn, n_heads=2,
        )
        model_temp = TemporalPredictionAE(base_for_temp).to(DEVICE)
        state = torch.load(temp_path, map_location=DEVICE, weights_only=True)
        model_temp.load_state_dict(state, strict=False)
        model_temp.eval()

        # Build temporal test dataset
        namespaces = df["entity_namespace"].values[test_idx]
        seq_test = SequenceAnomalyDataset(
            X[test_idx], y_test, namespaces, n_feat,
        )
        scores_temp, labels_temp = evaluate_temporal_model(
            model_temp, seq_test, DEVICE, batch_size=256,
        )
        np.save(os.path.join(SAVE_DIR, "scores_temporal_test.npy"), scores_temp)
        np.save(os.path.join(SAVE_DIR, "y_test_temporal.npy"), labels_temp)

        # Score validation set for temporal model (all normal)
        ns_val = df["entity_namespace"].values[val_idx]
        seq_val = SequenceAnomalyDataset(
            X[val_idx], y_val, ns_val, n_feat,
        )
        val_scores_temp, _ = evaluate_temporal_model(
            model_temp, seq_val, DEVICE, batch_size=256,
        )
        np.save(os.path.join(SAVE_DIR, "scores_temporal_val.npy"), val_scores_temp)
        results.append(evaluate_model("Temporal Prediction", scores_temp, labels_temp, val_scores_temp))
        print(f"  Temporal test: {len(scores_temp)} pairs ({(labels_temp == 1).sum()} attack pairs)")

    # 7. DeepSAD Weighted (val scores only)
    dsw_path = os.path.join(SAVE_DIR, "attn_ae_deepsad_weighted.pt")
    dsw_test_path = os.path.join(SAVE_DIR, "scores_deepsad_weighted_test.npy")
    if os.path.exists(dsw_path) and os.path.exists(dsw_test_path):
        dsw_val_path = os.path.join(SAVE_DIR, "scores_deepsad_weighted_val.npy")
        if not os.path.exists(dsw_val_path):
            print("\n--- DeepSAD Weighted (val scores) ---")
            model_dsw = AttentionFusionAutoencoder(
                n_audit=N_AUDIT, n_logs=N_LOGS, n_metrics=N_METRICS, n_network=N_NETWORK,
                z_audit=Z_AUDIT, z_logs=Z_LOGS, z_metrics=Z_METRICS, z_network=Z_NETWORK,
                d_attn=d_attn, n_heads=2,
            ).to(DEVICE)
            state = torch.load(dsw_path, map_location=DEVICE, weights_only=True)
            model_dsw.load_state_dict(state, strict=False)
            model_dsw.eval()
            val_ds_dsw = AnomalyDatasetExt(X[val_idx], np.zeros(len(val_idx)), n_feat)
            val_dl_dsw = DataLoader(val_ds_dsw, batch_size=1024, shuffle=False)
            model_dsw.calibrate_thresholds(val_dl_dsw, device=DEVICE, percentile=95.0)
            all_dsw_val = []
            with torch.no_grad():
                for batch in val_dl_dsw:
                    x_a, x_l, x_m, x_n, _ = [b.to(DEVICE) for b in batch]
                    r = model_dsw.anomaly_score_adaptive(x_a, x_l, x_m, x_n, per_modality=True)
                    all_dsw_val.append(r["max_norm"].cpu().numpy())
            dsw_val_scores = np.concatenate(all_dsw_val)
            np.save(dsw_val_path, dsw_val_scores)
            print(f"  Saved {dsw_val_path}")
            scores_dsw = np.load(dsw_test_path)
            results.append(evaluate_model("DeepSAD Weighted (MAX-NORM)", scores_dsw, y_test, dsw_val_scores))

    # 8. Multi-Step Temporal (val scores only)
    ms_path = os.path.join(SAVE_DIR, "temporal_multistep.pt")
    ms_test_path = os.path.join(SAVE_DIR, "scores_multistep_test.npy")
    if os.path.exists(ms_path) and os.path.exists(ms_test_path):
        ms_val_path = os.path.join(SAVE_DIR, "scores_multistep_val.npy")
        if not os.path.exists(ms_val_path):
            print("\n--- Multi-Step Temporal h=3 (val scores) ---")
            from src.models.temporal_prediction import (
                TemporalPredictionAE_MultiStep,
                SequenceAnomalyDataset_MultiStep,
                evaluate_multistep_model,
            )
            base_ms = AttentionFusionAutoencoder(
                n_audit=N_AUDIT, n_logs=N_LOGS, n_metrics=N_METRICS, n_network=N_NETWORK,
                z_audit=Z_AUDIT, z_logs=Z_LOGS, z_metrics=Z_METRICS, z_network=Z_NETWORK,
                d_attn=d_attn, n_heads=2,
            )
            model_ms = TemporalPredictionAE_MultiStep(base_ms, horizons=3).to(DEVICE)
            state = torch.load(ms_path, map_location=DEVICE, weights_only=True)
            model_ms.load_state_dict(state, strict=False)
            model_ms.eval()
            ns_val = df["entity_namespace"].values[val_idx]
            seq_val_ms = SequenceAnomalyDataset_MultiStep(
                X[val_idx], y_val, ns_val, n_feat, horizons=3,
            )
            val_scores_ms, _ = evaluate_multistep_model(model_ms, seq_val_ms, DEVICE, batch_size=256)
            np.save(ms_val_path, val_scores_ms)
            print(f"  Saved {ms_val_path} ({len(val_scores_ms)} pairs)")

    # 9. TMFA-GRU (val scores only)
    tmfa_path = os.path.join(SAVE_DIR, "tmfa_gru.pt")
    tmfa_test_path = os.path.join(SAVE_DIR, "scores_tmfa_test.npy")
    if os.path.exists(tmfa_path) and os.path.exists(tmfa_test_path):
        tmfa_val_path = os.path.join(SAVE_DIR, "scores_tmfa_val.npy")
        if not os.path.exists(tmfa_val_path):
            print("\n--- TMFA-GRU (val scores) ---")
            from src.models.temporal_fusion_ae import TemporalAnomalyDataset, TemporalFusionAutoencoder
            model_tmfa = TemporalFusionAutoencoder(seq_len=5, rnn_type="gru").to(DEVICE)
            state = torch.load(tmfa_path, map_location=DEVICE, weights_only=True)
            model_tmfa.load_state_dict(state, strict=False)
            model_tmfa.eval()
            val_tds = TemporalAnomalyDataset(X[val_idx], y_val, seq_len=5)
            val_tdl = DataLoader(val_tds, batch_size=256, shuffle=False)
            all_tmfa_val = []
            with torch.no_grad():
                for batch in val_tdl:
                    x_a, x_l, x_m, x_n, _ = [b.to(DEVICE) for b in batch]
                    s = model_tmfa.anomaly_score(x_a, x_l, x_m, x_n)
                    all_tmfa_val.append(s.cpu().numpy())
            val_scores_tmfa = np.concatenate(all_tmfa_val)
            np.save(tmfa_val_path, val_scores_tmfa)
            print(f"  Saved {tmfa_val_path} ({len(val_scores_tmfa)} scores)")

    # Summary
    print("\n" + "=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)
    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False))

    csv_path = os.path.join(SAVE_DIR, "evaluation_summary_v3.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"\nSaved: {csv_path}")
    print("Done!")


if __name__ == "__main__":
    main()
