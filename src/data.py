"""Carga y preparación del dataset real de PrevIA.

Fuente de datos: *CDC Diabetes Health Indicators* (UCI Machine Learning
Repository, id 891). Se trata del *Behavioral Risk Factor Surveillance System
(BRFSS)* 2015 de los Centros para el Control y la Prevención de Enfermedades
(CDC) de EE. UU.: 253,680 adultos con 21 variables de salud, demografía y
estilo de vida, y el desenlace binario de diabetes/prediabetes.

Citación (APA 7ª):
    CDC Diabetes Health Indicators [Dataset]. (2017). UCI Machine Learning
    Repository. https://doi.org/10.24432/C53919

El dataset se descarga una vez (vía ``ucimlrepo``) y se cachea en CSV para
que el resto del pipeline sea reproducible y offline.
"""
from __future__ import annotations

import pandas as pd

from src.config import FEATURES, RAW_DATA_PATH, TARGET


def fetch_real_dataset() -> pd.DataFrame:
    """Descarga el dataset real desde UCI (id 891) y lo devuelve como DataFrame.

    Requiere el paquete ``ucimlrepo`` (método oficial de UCI).
    """
    from ucimlrepo import fetch_ucirepo  # import perezoso para no forzar la dependencia

    dataset = fetch_ucirepo(id=891)
    X = dataset.data.features
    y = dataset.data.targets
    df = pd.concat([X, y], axis=1)
    # Estandarizamos el nombre del desenlace.
    df = df.rename(columns={y.columns[0]: TARGET})
    return df[FEATURES + [TARGET]]


def load_dataset(path=RAW_DATA_PATH) -> pd.DataFrame:
    """Devuelve el dataset real, descargándolo y cacheándolo si no existe."""
    if path.exists():
        return pd.read_csv(path)

    print("Descargando dataset real CDC Diabetes Health Indicators (UCI id 891)...")
    df = fetch_real_dataset()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


# Alias para mantener compatibilidad con llamadas previas.
load_or_generate = load_dataset


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """Resumen descriptivo: prevalencia y balance por variable."""
    rows = {
        "n_filas": len(df),
        "n_columnas": len(df.columns),
        "prevalencia_diabetes": round(float(df[TARGET].mean()), 4),
        "positivos": int(df[TARGET].sum()),
        "negativos": int((1 - df[TARGET]).sum()),
    }
    return pd.DataFrame([rows])


if __name__ == "__main__":
    df = load_dataset()
    print(f"Dataset real: {df.shape[0]} filas x {df.shape[1]} columnas")
    print(f"Prevalencia de diabetes/prediabetes: {df[TARGET].mean():.2%}")
    print("\nPrimeras filas:")
    print(df.head())
    print("\nBalance de la variable objetivo:")
    print(df[TARGET].value_counts())
