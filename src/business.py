"""Modelo de negocio y viabilidad económica de PrevIA.

Incluye la calculadora de TCO (costo total de propiedad), flujo de caja y ROI a
3 años con tabla anual, así como el Business Model Canvas en estructura de datos
y escenarios financieros (optimista, base, pesimista).
"""
from __future__ import annotations

from typing import Dict, List


def _projection(
    licencias: List[int],
    precio: float,
    fixed_annual: float,
    soporte_por_licencia: float,
) -> Dict:
    """Proyección financiera a 3 años consistente.

    Devuelve flujo de caja por año, acumulados, TCO, ROI y punto de equilibrio.
    """
    years = [1, 2, 3]
    rows = []
    ing_cum = 0.0
    cost_cum = 0.0
    cash_cum = 0.0
    payback = None

    for i, year in enumerate(years):
        n = licencias[i]
        ingresos = n * precio
        costos = fixed_annual + n * soporte_por_licencia
        flujo = ingresos - costos

        ing_cum += ingresos
        cost_cum += costos
        cash_cum += flujo

        if payback is None and cash_cum >= 0:
            payback = year

        rows.append(
            {
                "year": year,
                "licencias": n,
                "ingresos": round(ingresos, 2),
                "costos": round(costos, 2),
                "flujo_neto": round(flujo, 2),
                "ingresos_acum": round(ing_cum, 2),
                "costos_acum": round(cost_cum, 2),
                "flujo_acum": round(cash_cum, 2),
            }
        )

    tco = cost_cum
    roi = (ing_cum - cost_cum) / cost_cum if cost_cum else 0.0

    return {
        "tco_3y": round(tco, 2),
        "ingresos_3y": round(ing_cum, 2),
        "flujo_neto_3y": round(cash_cum, 2),
        "roi_3y": roi,
        "payback_anio": payback,
        "detalle": rows,
    }


# Costos fijos anuales (USD).
COSTOS_FIJOS = {
    "equipo": 240_000.0,          # 6 personas (data science, MLOps, datos, producto, clínico, compliance)
    "infraestructura_cloud": 18_000.0,
    "adquisicion_datos": 15_000.0,
    "cumplimiento_certificaciones": 30_000.0,
    "ventas_marketing": 60_000.0,
}
FIXED_ANNUAL = sum(COSTOS_FIJOS.values())  # 363,000 USD/año
SOPORTE_POR_LICENCIA = 350.0


def compute_tco_roi(
    licencias: List[int] | None = None,
    precio_anual_por_licencia: float = 12_000.0,
    fixed_annual: float = FIXED_ANNUAL,
    soporte_por_licencia: float = SOPORTE_POR_LICENCIA,
    ahorro_por_deteccion: float = 4_200.0,
    detecciones_adicionales_anuales: int = 320,
) -> Dict:
    """Calcula TCO, flujo de caja y ROI a 3 años (escenario base por defecto)."""
    if licencias is None:
        licencias = [40, 64, 92]

    result = _projection(licencias, precio_anual_por_licencia, fixed_annual, soporte_por_licencia)

    # Valor clínico evitado para el cliente (ahorro por detección temprana).
    ahorro_total = sum(
        ahorro_por_deteccion * detecciones_adicionales_anuales * (1 + 0.6 * i)
        for i in range(3)
    )
    result["ahorro_clinico_3y"] = round(ahorro_total, 2)

    return result


def compute_scenarios() -> Dict[str, Dict]:
    """Escenarios financieros: optimista, base y pesimista."""
    return {
        "Optimista": _projection([60, 100, 140], 13_000.0, FIXED_ANNUAL, SOPORTE_POR_LICENCIA),
        "Base": _projection([40, 64, 92], 12_000.0, FIXED_ANNUAL, SOPORTE_POR_LICENCIA),
        "Pesimista": _projection([20, 32, 45], 10_000.0, FIXED_ANNUAL * 1.1, SOPORTE_POR_LICENCIA * 1.4),
    }


def scenarios_summary() -> List[Dict]:
    """Resumen comparativo de escenarios para tabla."""
    summary = []
    for name, s in compute_scenarios().items():
        summary.append(
            {
                "Escenario": name,
                "Licencias (Año 3)": s["detalle"][-1]["licencias"],
                "Ingresos 3 años (USD)": s["ingresos_3y"],
                "TCO 3 años (USD)": s["tco_3y"],
                "Flujo neto 3 años (USD)": s["flujo_neto_3y"],
                "ROI 3 años": f"{s['roi_3y']:.0%}",
                "Payback (año)": s["payback_anio"],
            }
        )
    return summary


BUSINESS_MODEL_CANVAS: Dict[str, List[str]] = {
    "Segmentos de clientes": [
        "Aseguradoras de salud (prevención y gestión de riesgo)",
        "Sistemas de salud y clínicas privadas",
        "Programas corporativos de bienestar",
    ],
    "Propuesta de valor": [
        "Identificación explicable de indicadores asociados a prediabetes/diabetes",
        "Reducción de complicaciones y costos asistenciales",
        "Trazabilidad ética y regulatoria (explicabilidad por paciente)",
    ],
    "Canales": [
        "Venta directa B2B y alianzas con consultoras de salud",
        "API integrable a sistemas de historia clínica electrónica",
        "Programas piloto co-diseñados con el cliente",
    ],
    "Relación con clientes": [
        "Equipo de implementación y gestión de cuenta",
        "Soporte clínico y revisión periódica de desempeño",
        "Comunidad de early adopters",
    ],
    "Fuentes de ingresos": [
        "Suscripción SaaS por licencia (asiento/clínico)",
        "Implementación y onboarding",
        "Módulo premium de analítica poblacional",
    ],
    "Recursos clave": [
        "Dataset clínico de calidad y gobernanza",
        "Equipo de ciencia de datos y MLOps",
        "Infraestructura cloud conforme a regulación sanitaria",
    ],
    "Actividades clave": [
        "Ingeniería de datos y etiquetado",
        "Entrenamiento, validación y retraining de modelos",
        "Cumplimiento normativo y auditorías",
    ],
    "Socios clave": [
        "Proveedores de datos epidemiológicos (p. ej. fuentes tipo CDC)",
        "Aliados de infraestructura cloud (HIPAA/GDPR)",
        "Sociedades médicas y de investigación",
    ],
    "Estructura de costos": [
        "Talento (data science, MLOps, clínico)",
        "Computación cloud y almacenamiento",
        "Cumplimiento y certificaciones",
        "Ventas y marketing B2B",
    ],
}
