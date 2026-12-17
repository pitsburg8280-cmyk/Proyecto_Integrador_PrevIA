"""Entrenamiento, evaluación y persistencia del modelo de PrevIA.

Modelo principal: HistGradientBoostingClassifier (gradient boosting basado en
histogramas) con ``class_weight='balanced'`` para compensar el desbalance del
desenlace. Se entrena además una regresión logística como *baseline* para
justificar la elección algorítmica de forma comparativa.
"""
from __future__ import annotations

import json
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    FEATURES,
    METRICS_PATH,
    MODEL_PATH,
    RANDOM_SEED,
    TARGET,
    TEST_SIZE,
)

# Hiperparámetros del gradient boosting basado en histogramas (más escalable
# y con class_weight nativo). Elegidos tras comparación con baseline logístico
# y regularización L2 para generalizar en datos tabulares clínicos.
MODEL_HYPERPARAMS = {
    "max_iter": 400,
    "learning_rate": 0.05,
    "min_samples_leaf": 30,
    "class_weight": "balanced",
    "l2_regularization": 1.0,
    "random_state": RANDOM_SEED,
}


def _classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> Dict[str, Any]:
    """Calcula las métricas de clasificación usadas como KPIs técnicos."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def split_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Partición estratificada para preservar la proporción del desenlace."""
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )


def split_data_3way(
    df: pd.DataFrame, val_size: float = 0.15
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Partición estratificada en entrenamiento / validación / prueba."""
    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=TEST_SIZE + val_size, random_state=RANDOM_SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=TEST_SIZE / (TEST_SIZE + val_size), random_state=RANDOM_SEED, stratify=y_temp
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def find_best_threshold(y_true: pd.Series, y_proba: np.ndarray) -> float:
    """Umbral de decisión que maximiza el F1 en el set de validación."""
    best_threshold, best_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        pred = (y_proba >= t).astype(int)
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best_f1:
            best_f1, best_threshold = f1, float(t)
    return best_threshold


def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> HistGradientBoostingClassifier:
    """Entrena el modelo principal con ponderación de clases (balanced)."""
    model = HistGradientBoostingClassifier(**MODEL_HYPERPARAMS)
    model.fit(X_train, y_train)
    return model


def train_baseline(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Baseline comparativo: regresión logística con escalado."""
    pipe = Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(max_iter=1000, random_state=RANDOM_SEED))])
    pipe.fit(X_train, y_train)
    return pipe


def evaluate(
    model: Any, X_test: pd.DataFrame, y_test: pd.Series, threshold: float = 0.5
) -> Dict[str, Any]:
    """Evalúa un clasificador y devuelve métricas con el umbral elegido."""
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    return _classification_metrics(y_test.values, y_pred, y_proba)


def save_artifacts(model: HistGradientBoostingClassifier, metrics: Dict[str, Any]) -> None:
    """Persiste el modelo y las métricas."""
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)


def load_model() -> HistGradientBoostingClassifier:
    """Carga el modelo entrenado desde disco."""
    return joblib.load(MODEL_PATH)


def load_metrics() -> Dict[str, Any]:
    """Carga las métricas persistidas."""
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)
