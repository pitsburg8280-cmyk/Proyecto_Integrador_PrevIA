"""Monitoreo de *data drift* y *concept drift* para el plan de MLOps.

Provee la métrica PSI (Population Stability Index) y simuladores que degradan
la distribución de entrada para demostrar cómo el pipeline de monitoreo
detectaría una deriva que exige retraining o rollback.
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.config import FEATURES, TARGET


def psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    """Population Stability Index entre la distribución de referencia y la actual.

    Valores de referencia: <0.1 sin deriva, 0.1–0.25 deriva incipiente,
    >0.25 deriva significativa.
    """
    expected = pd.Series(expected).dropna()
    actual = pd.Series(actual).dropna()
    if expected.nunique() <= 5:
        bins = min(bins, expected.nunique())

    breaks = np.linspace(expected.min(), expected.max(), bins + 1)
    # Permitimos el borde superior con un pequeño epsilon para no perder el máximo.
    breaks[-1] = np.inf

    e_counts = np.histogram(expected, bins=breaks)[0]
    a_counts = np.histogram(actual, bins=breaks)[0]

    e_ratio = e_counts / max(e_counts.sum(), 1)
    a_ratio = a_counts / max(a_counts.sum(), 1)

    # Suavizado estándar para evitar división por cero.
    e_ratio = np.clip(e_ratio, 1e-6, None)
    a_ratio = np.clip(a_ratio, 1e-6, None)

    return float(np.sum((a_ratio - e_ratio) * np.log(a_ratio / e_ratio)))


def compute_psi_all(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    """Calcula PSI por variable entre dos conjuntos."""
    rows = []
    for col in FEATURES:
        rows.append({"feature": col, "psi": psi(reference[col], current[col])})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def simulate_data_drift(df: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    """Simula un cambio de población: pacientes más envejecidos y con mayor IMC.

    Esto degrada la distribución de entrada sin alterar la relación
    característica→desenlace (es *data drift*, no *concept drift*).
    """
    rng = np.random.default_rng(seed)
    drifted = df.copy()
    drifted["age"] = np.clip(df["age"] + rng.integers(5, 20, size=len(df)), 18, 90)
    drifted["bmi"] = np.clip(df["bmi"] + rng.normal(2.5, 1.5, size=len(df)), 15, 65)
    return drifted


def simulate_concept_drift(df: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    """Simula *concept drift*: cambia la relación riesgo→desenlace.

    Se introduce ruido en la etiqueta para emular un cambio de protocolo de
    diagnóstico o de definición del desenlace.
    """
    rng = np.random.default_rng(seed)
    drifted = df.copy()
    flip = rng.random(len(df)) < 0.08
    drifted.loc[flip, TARGET] = 1 - drifted.loc[flip, TARGET]
    return drifted
