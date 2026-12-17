"""Explicabilidad del modelo de PrevIA mediante valores SHAP.

SHAP (SHapley Additive exPlanations) descompone cada predicción en la
contribución aditiva de cada variable, lo que permite cumplir con el requisito
de transparencia/explicabilidad exigido por la regulación en salud.
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
import shap

from src.config import FEATURE_INFO, FEATURES


def compute_shap(model: Any, X: pd.DataFrame, max_samples: int = 500) -> Dict[str, Any]:
    """Calcula valores SHAP para una muestra de referencia."""
    background = X.iloc[:100]
    explainer = shap.TreeExplainer(model)
    sample = X.iloc[:max_samples]
    shap_values = explainer.shap_values(sample)
    # GradientBoosting devuelve un array 2D; TreeExplainer en sklearn puede
    # devolver lista según versión. Normalizamos a matriz (n, p).
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    shap_values = np.asarray(shap_values).reshape(sample.shape)
    return {"explainer": explainer, "shap_values": shap_values, "X_sample": sample}


def global_importance(shap_values: np.ndarray, X: pd.DataFrame) -> pd.DataFrame:
    """Importancia global: media del valor absoluto SHAP por variable."""
    importances = np.abs(shap_values).mean(axis=0)
    return (
        pd.DataFrame({"feature": FEATURES, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def local_explanation(shap_values: np.ndarray, X_sample: pd.DataFrame, index: int = 0) -> pd.DataFrame:
    """Contribución (positiva/negativa) de cada variable para un paciente."""
    row = shap_values[index]
    return (
        pd.DataFrame(
            {
                "feature": FEATURES,
                "contribucion": row,
                "valor_actual": X_sample.iloc[index].values,
            }
        )
        .reindex(row.argsort()[::-1])
        .reset_index(drop=True)
    )


def explain_single(model: Any, patient: pd.DataFrame) -> Dict[str, Any]:
    """Explica la predicción de un único paciente.

    Devuelve la probabilidad, la predicción binaria y el top de variables que
    empujan la decisión en cada dirección.
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(patient)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    shap_values = np.asarray(shap_values).reshape(patient.shape)

    proba = float(model.predict_proba(patient)[:, 1][0])
    ev = np.asarray(explainer.expected_value).ravel()
    base = float(ev[1] if ev.size > 1 else ev[0])

    contributions = pd.DataFrame(
        {
            "feature": FEATURES,
            "label": [FEATURE_INFO[f]["label"] for f in FEATURES],
            "value": patient.iloc[0].values,
            "shap": shap_values[0],
        }
    ).sort_values("shap", ascending=False)

    return {
        "probability": proba,
        "base_value": base,
        "top_risk": contributions.head(5).to_dict("records"),
        "top_protective": contributions.tail(5).to_dict("records"),
        "shap_values": shap_values[0],
    }
