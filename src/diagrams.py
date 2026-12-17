"""Generación de diagramas de apoyo para el documento y la app.

Incluye el diagrama de arquitectura end-to-end de PrevIA y la curva de
validación (ROC). Se usa matplotlib con backend Agg para compatibilidad.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from src.config import ASSETS_DIR

COLORS = {
    "data": "#2E86AB",
    "store": "#3D5A80",
    "process": "#4B7BEC",
    "model": "#8854D0",
    "serving": "#20BF6B",
    "consume": "#EB3B5A",
    "mlops": "#F7B731",
    "gov": "#FC5C65",
}


def _box(ax, x, y, w, h, text, color, fontsize=9):
    """Dibuja una caja redondeada con texto centrado."""
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.04",
            linewidth=1.4, edgecolor=color, facecolor=color, alpha=0.92,
        )
    )
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, color="white", fontweight="bold", wrap=True)


def _arrow(ax, x1, y1, x2, y2, color="#555555"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4))


def architecture_diagram(output_path=None):
    """Diagrama end-to-end de la arquitectura de la solución."""
    fig, ax = plt.subplots(figsize=(13, 7.5))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 7.5)
    ax.axis("off")

    ax.text(6.5, 7.15, "PrevIA - Arquitectura end-to-end de la solución",
            ha="center", va="center", fontsize=14, fontweight="bold", color="#1B2A49")

    # Fila de pipeline principal (ingesta -> consumo).
    _box(ax, 0.3, 5.4, 2.0, 1.1, "Fuentes de datos\n(EHR · CDC BRFSS ·\nwearables)", COLORS["data"])
    _box(ax, 2.7, 5.4, 1.8, 1.1, "Ingesta\n(batch + streaming)", COLORS["data"], 8)
    _box(ax, 4.9, 5.4, 1.9, 1.1, "Almacenamiento\n(data lake +\nfeature store)", COLORS["store"], 8)
    _box(ax, 7.2, 5.4, 1.9, 1.1, "Procesamiento\n(limpieza + feature\nengineering)", COLORS["process"], 8)
    _box(ax, 9.5, 5.4, 1.6, 1.1, "Modelado\n(HistGB +\nvalidación)", COLORS["model"], 8)
    _box(ax, 11.2, 5.4, 1.5, 1.1, "Serving\n(API REST\nreal-time)", COLORS["serving"], 8)

    _arrow(ax, 2.3, 5.95, 2.7, 5.95)
    _arrow(ax, 4.5, 5.95, 4.9, 5.95)
    _arrow(ax, 6.8, 5.95, 7.2, 5.95)
    _arrow(ax, 9.1, 5.95, 9.5, 5.95)
    _arrow(ax, 11.1, 5.95, 11.2, 5.95)

    # Consumo (debajo del serving).
    _box(ax, 10.4, 3.9, 2.2, 0.9, "Consumo\n(dashboard clínico ·\nalertas · API EHR)", COLORS["consume"], 8)
    _arrow(ax, 11.95, 5.4, 11.5, 4.8)

    # Banda de MLOps (abajo).
    _box(ax, 0.3, 1.5, 12.4, 1.3,
         "MLOps: CI/CD para ML · despliegue Canary + A/B · monitoreo de data/concept drift (PSI) ·\nretraining automatizado · criterios de rollback · model registry",
         COLORS["mlops"], 10)
    _arrow(ax, 6.5, 2.8, 6.5, 3.9, "#B7791F")
    _arrow(ax, 1.3, 2.8, 1.3, 5.4)
    _arrow(ax, 12.5, 2.8, 12.5, 5.4)

    # Banda de gobernanza y ética (lateral/arriba).
    _box(ax, 0.3, 0.15, 12.4, 0.95,
         "Gobernanza y ética: explicabilidad SHAP · model card · sesgo y equidad · cumplimiento GDPR/HIPAA · auditoría humana (human-in-the-loop)",
         COLORS["gov"], 9)
    _arrow(ax, 6.5, 1.1, 6.5, 1.5, "#B03A3A")

    plt.tight_layout()
    if output_path is None:
        output_path = ASSETS_DIR / "arquitectura.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_path


if __name__ == "__main__":
    path = architecture_diagram()
    print(f"Diagrama generado en: {path}")
