"""Pipeline de entrenamiento de PrevIA.

Ejecución:
    python train.py

Flujo: carga del dataset real (CDC/UCI) -> split -> baseline (logística) ->
modelo principal (gradient boosting) -> evaluación comparativa (umbral
calibrado en validación) -> explicabilidad SHAP -> persistencia de artefactos.
"""
from __future__ import annotations

import sys

import numpy as np

from src.config import SHAP_MATRIX_PATH, TARGET
from src.data import load_dataset
from src.explain import compute_shap, global_importance
from src.model import (
    evaluate,
    find_best_threshold,
    save_artifacts,
    split_data_3way,
    train_baseline,
    train_model,
)


def _fix_encoding() -> None:
    """Evita UnicodeEncodeError en consolas Windows con codepage cp1252."""
    if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except AttributeError:
            pass


def main() -> None:
    _fix_encoding()
    print("=" * 70)
    print("PrevIA - Pipeline de entrenamiento")
    print("=" * 70)

    print("\n[1/6] Cargando dataset real CDC Diabetes Health Indicators (UCI id 891)...")
    df = load_dataset()
    print(f"      {df.shape[0]} filas | prevalencia diabetes/prediabetes {df[TARGET].mean():.2%}")

    print("\n[2/6] Particion estratificada (train/val/test)...")
    X_train, X_val, X_test, y_train, y_val, y_test = split_data_3way(df)
    print(f"      Train {X_train.shape[0]} | Val {X_val.shape[0]} | Test {X_test.shape[0]}")

    print("\n[3/6] Baseline: regresion logistica (umbral calibrado)...")
    baseline = train_baseline(X_train, y_train)
    y_val_proba_lr = baseline.predict_proba(X_val)[:, 1]
    lr_threshold = find_best_threshold(y_val, y_val_proba_lr)
    base_metrics = evaluate(baseline, X_test, y_test, threshold=lr_threshold)
    print(f"      Umbral {lr_threshold:.2f} | ROC-AUC {base_metrics['roc_auc']:.3f} | F1 {base_metrics['f1']:.3f} | recall {base_metrics['recall']:.3f}")

    print("\n[4/6] Modelo principal: gradient boosting (class_weight balanced)...")
    model = train_model(X_train, y_train)
    y_val_proba = model.predict_proba(X_val)[:, 1]
    best_threshold = find_best_threshold(y_val, y_val_proba)
    print(f"      Umbral optimo en validacion (max F1): {best_threshold:.3f}")

    metrics = evaluate(model, X_test, y_test, threshold=best_threshold)
    for k, v in metrics.items():
        if k != "confusion_matrix":
            print(f"      {k:<12} {v:.3f}")

    print("\n[5/6] Explicabilidad (SHAP) y persistencia...")
    shap_pack = compute_shap(model, X_test)
    importance = global_importance(shap_pack["shap_values"], shap_pack["X_sample"])
    print("      Top-5 variables por importancia SHAP:")
    for _, row in importance.head(5).iterrows():
        print(f"        - {row['feature']:<22} {row['importance']:.4f}")

    SHAP_MATRIX_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(SHAP_MATRIX_PATH, shap_pack["shap_values"])
    metrics["threshold"] = best_threshold
    metrics["baseline"] = {k: v for k, v in base_metrics.items() if k != "confusion_matrix"}
    metrics["baseline"]["threshold"] = lr_threshold
    save_artifacts(model, metrics)

    print("\n[6/6] Entrenamiento completado. Modelo y metricas guardados en /models.")
    print(f"  Umbral de decision clinica: {best_threshold:.3f}")


if __name__ == "__main__":
    main()
