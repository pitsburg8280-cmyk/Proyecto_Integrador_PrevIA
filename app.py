"""Aplicación Streamlit de PrevIA.

PrevIA: plataforma de predicción temprana y explicable del riesgo de diabetes
tipo 2. Este front-end integra el predictor interactivo, la explicabilidad
(SHAP), el plan de MLOps/monitoreo, el modelo de negocio y la gobernanza ética.

Ejecución:
    streamlit run app.py
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

from src.business import BUSINESS_MODEL_CANVAS, compute_scenarios, compute_tco_roi, scenarios_summary
from src.config import (
    AGE_LABELS,
    BASE_DIR,
    FEATURES,
    FEATURE_INFO,
    METRICS_PATH,
    MODEL_PATH,
    TARGET,
)
from src.drift import (
    compute_psi_all,
    simulate_concept_drift,
    simulate_data_drift,
)
from src.explain import global_importance
from src.model import evaluate, load_metrics, load_model

st.set_page_config(
    page_title="PrevIA · Identificación explicable del riesgo de diabetes",
    page_icon="🩺",
    layout="wide",
)

LOGO_PATH = BASE_DIR / "logo_ipl.png"


# --------------------------------------------------------------------------- #
# Carga cacheada de artefactos
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def get_model():
    return load_model()


@st.cache_resource(show_spinner=False)
def get_explainer():
    model = get_model()
    return shap.TreeExplainer(model)


@st.cache_data(show_spinner=False)
def get_metrics() -> Dict[str, Any]:
    return load_metrics()


@st.cache_data(show_spinner=False)
def get_data():
    from src.data import load_dataset

    return load_dataset()


def render_logo() -> None:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=180)


# --------------------------------------------------------------------------- #
# Utilidades de UI
# --------------------------------------------------------------------------- #
def section_heading(title: str, icon: str, description: str) -> None:
    st.markdown(f"## {icon} {title}")
    st.markdown(description)


def render_feature_input(prefix: str = "") -> Dict[str, Any]:
    """Renderiza los widgets de entrada para las 21 variables y devuelve los valores."""
    values: Dict[str, Any] = {}
    cols = st.columns(3)
    for i, feat in enumerate(FEATURES):
        info = FEATURE_INFO[feat]
        col = cols[i % 3]
        with col:
            lo, hi = info["min"], info["max"]
            if hi - lo == 1 and info["step"] == 1:
                values[feat] = st.selectbox(
                    info["label"], options=[0, 1],
                    format_func=lambda v, f=feat: _binary_label(f, v),
                    key=f"{prefix}{feat}",
                    help=info["help"],
                )
            elif feat == "Age":
                values[feat] = st.select_slider(
                    info["label"], options=list(range(1, 14)),
                    value=7, format_func=lambda v: AGE_LABELS.get(v, str(v)),
                    key=f"{prefix}{feat}", help=info["help"],
                )
            elif feat == "GenHlth":
                values[feat] = st.select_slider(
                    info["label"], options=list(range(1, 6)), value=3,
                    format_func=lambda v: {1: "1·Excelente", 2: "2·Muy buena", 3: "3·Buena", 4: "4·Regular", 5: "5·Mala"}.get(v, str(v)),
                    key=f"{prefix}{feat}", help=info["help"],
                )
            else:
                values[feat] = st.slider(
                    info["label"], int(lo), int(hi), int((lo + hi) / 2),
                    key=f"{prefix}{feat}", help=info["help"],
                )
    return values


def _binary_label(feature: str, value: int) -> str:
    if feature == "Sex":
        return "Masculino" if value else "Femenino"
    return "Sí" if value else "No"


# --------------------------------------------------------------------------- #
# Secciones
# --------------------------------------------------------------------------- #
def seccion_resumen() -> None:
    section_heading(
        "Resumen Ejecutivo", "📋",
        "Síntesis estratégica de una página: oportunidad, solución, ventaja "
        "competitiva y petición de recursos.",
    )
    metrics = get_metrics()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ROC-AUC (test)", f"{metrics['roc_auc']:.3f}")
    c2.metric("Recall / Sensibilidad", f"{metrics['recall']:.3f}")
    c3.metric("Precisión", f"{metrics['precision']:.3f}")
    c4.metric("F1", f"{metrics['f1']:.3f}")

    st.markdown("---")
    left, right = st.columns([3, 2])
    with left:
        st.markdown(
            """
### La oportunidad
La diabetes tipo 2 afecta a más de **530 millones de adultos** en el mundo y su
reconocimiento llega tarde en una proporción elevada de casos, cuando ya hay
complicaciones (retinopatía, nefropatía, enfermedad cardiovascular). El cribado
tradicional depende de visitas periódicas y deja fuera a poblaciones con menos
acceso a salud.

### La solución
**PrevIA** es una plataforma que estima, de forma **explicable**, el riesgo de
que una persona presente indicadores asociados con **prediabetes o diabetes** a
partir de 21 variables de salud, demografía y estilo de vida (fuente: *CDC BRFSS
2015*). Cada predicción se acompaña de una explicación SHAP que dice **por qué**
se clasifica a cada paciente, habilitando una intervención clínica informada.
PrevIA es una herramienta experimental de *clasificación de riesgo*: no predice
la aparición futura de la enfermedad ni constituye un diagnóstico médico.

### La ventaja competitiva
- **Explicabilidad por paciente** (SHAP) integrada en el flujo clínico.
- **MLOps maduro**: CI/CD para ML, monitoreo de *data/concept drift*, retraining
  automatizado y rollback.
- **Gobernanza ética** alineada a regulación (privacidad, equidad, model card).
"""
        )
    with right:
        st.markdown("### Ficha técnica")
        st.markdown(
            f"""
| Campo | Valor |
|---|---|
| Dominio | Salud / prevención |
| Dataset | CDC BRFSS 2015 (253,680 filas) |
| Modelo | Gradient boosting (histogramas) |
| Explicabilidad | SHAP |
| Umbral clínico | {metrics['threshold']:.2f} |
| Despliegue | API REST · Canary · A/B |
| Petición | Ver sección *Modelo de negocio* |
"""
        )
    st.info(
        "💡 Este dashboard es el **prototipo funcional** del proyecto: navega por "
        "las secciones del menú lateral para probar el predictor, la "
        "explicabilidad, el monitoreo y el modelo de negocio."
    )


def seccion_predictor() -> None:
    section_heading(
        "Predictor Interactivo", "🩺",
        "Introduce los datos de un paciente y obtén el riesgo de diabetes junto "
        "con la explicación SHAP de la decisión.",
    )
    st.warning(
        "⚠️ PrevIA es una herramienta experimental de apoyo a la decisión clínica: "
        "su resultado no constituye un diagnóstico médico y no sustituye la "
        "evaluación de un profesional de la salud."
    )
    st.markdown("### Datos del paciente")
    values = render_feature_input(prefix="p_")
    patient = pd.DataFrame([[values[f] for f in FEATURES]], columns=FEATURES)

    predict = st.button("🔍 Predecir riesgo", type="primary", use_container_width=True)

    if predict:
        model = get_model()
        explainer = get_explainer()
        proba = float(model.predict_proba(patient)[:, 1][0])
        threshold = get_metrics()["threshold"]
        prediction = int(proba >= threshold)

        # Valores SHAP para el paciente.
        shap_values = np.asarray(explainer.shap_values(patient)).reshape(1, -1)
        ev = np.asarray(explainer.expected_value).ravel()
        base_value = float(ev[1] if ev.size > 1 else ev[0])

        left, right = st.columns([1, 1])
        with left:
            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number+delta",
                    value=proba * 100,
                    number={"suffix": "%", "valueformat": ".1f"},
                    title={"text": "Riesgo estimado de diabetes/prediabetes"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#EB3B5A"},
                        "steps": [
                            {"range": [0, 30], "color": "#d4f4dd"},
                            {"range": [30, 70], "color": "#fff3c4"},
                            {"range": [70, 100], "color": "#ffd0d0"},
                        ],
                        "threshold": {
                            "line": {"color": "#1B2A49", "width": 3},
                            "thickness": 0.8,
                            "value": threshold * 100,
                        },
                    },
                )
            )
            fig.update_layout(height=320, margin=dict(t=60, b=10, l=20, r=20))
            st.plotly_chart(fig, use_container_width=True)

            color = "#EB3B5A" if prediction else "#20BF6B"
            label = "Riesgo elevado (derivar a evaluación clínica)" if prediction else "Riesgo bajo (seguimiento habitual)"
            st.markdown(
                f"<div style='background:{color};color:white;padding:12px 16px;"
                f"border-radius:8px;font-weight:600;text-align:center'>{label}</div>",
                unsafe_allow_html=True,
            )
            st.caption(f"Umbral de decisión calibrado: {threshold:.2f} (probabilidad)")

        with right:
            st.markdown("### Explicación SHAP (¿por qué?)")
            contrib = pd.DataFrame(
                {
                    "Variable": [FEATURE_INFO[f]["label"] for f in FEATURES],
                    "Contribución": shap_values[0],
                }
            ).sort_values("Contribución", key=abs, ascending=False)
            contrib = contrib[contrib["Contribución"].abs() > 1e-3]
            contrib = contrib.sort_values("Contribución")

            colors = ["#20BF6B" if v < 0 else "#EB3B5A" for v in contrib["Contribución"]]
            fig2 = go.Figure(
                go.Bar(
                    x=contrib["Contribución"],
                    y=contrib["Variable"],
                    orientation="h",
                    marker_color=colors,
                )
            )
            fig2.add_vline(x=0, line_color="#555555", line_width=1)
            fig2.update_layout(
                height=340,
                margin=dict(t=10, b=10, l=10, r=10),
                xaxis_title="Contribución a la probabilidad (log-odds)",
                yaxis_title=None,
            )
            st.plotly_chart(fig2, use_container_width=True)
            st.caption(
                f"Valor base (probabilidad promedio de la población): "
                f"{1 / (1 + np.exp(-base_value)):.2%}. Las barras verdes reducen el "
                "riesgo; las rojas lo aumentan."
            )


def seccion_explicabilidad() -> None:
    section_heading(
        "Explicabilidad Global", "🔬",
        "Importancia de cada variable en el modelo (media del valor absoluto "
        "SHAP sobre la muestra de test).",
    )
    model = get_model()
    X_test = get_data()[FEATURES].iloc[:1000]

    @st.cache_resource(show_spinner=False)
    def _shap_pack():
        explainer = shap.TreeExplainer(model)
        sv = np.asarray(explainer.shap_values(X_test)).reshape(X_test.shape)
        return sv, X_test

    shap_values, X_sample = _shap_pack()
    importance = global_importance(shap_values, X_sample)

    left, right = st.columns([3, 2])
    with left:
        fig = go.Figure(
            go.Bar(
                x=importance["importance"],
                y=[FEATURE_INFO[f]["label"] for f in importance["feature"]],
                orientation="h",
                marker_color="#4B7BEC",
            )
        )
        fig.update_layout(
            height=560,
            margin=dict(t=10, b=10, l=10, r=10),
            xaxis_title="Importancia SHAP (media |SHAP|)",
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown("### Lectura clínica")
        st.markdown(
            """
Los factores más influyentes coinciden con la evidencia epidemiológica de la
diabetes tipo 2:

1. **Salud general percibida** (GenHlth)
2. **Hipertensión arterial** (HighBP)
3. **Edad** (Age)
4. **Índice de masa corporal** (BMI)
5. **Colesterol alto** (HighChol)

Esta coherencia entre el modelo y el conocimiento médico es una validación
cualitativa clave para la adopción clínica: el modelo no solo predice, sino que
lo hace por las razones correctas.
"""
        )
    st.markdown("### Diccionario de variables")
    st.dataframe(
        pd.DataFrame(
            [
                {"Variable": f, "Descripción": FEATURE_INFO[f]["label"], "Rango": f"{FEATURE_INFO[f]['min']}–{FEATURE_INFO[f]['max']}"}
                for f in FEATURES
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )


def seccion_mlops() -> None:
    section_heading(
        "Plan de MLOps y Monitoreo", "⚙️",
        "CI/CD para ML, estrategia de despliegue, monitoreo de deriva, retraining "
        "y criterios de rollback.",
    )
    arch_path = BASE_DIR / "assets" / "arquitectura.png"
    if arch_path.exists():
        st.image(str(arch_path), use_column_width=True)

    st.markdown("### Simulador de monitoreo (data drift / concept drift)")
    st.markdown(
        "Selecciona un escenario para ver cómo el pipeline detecta degradación "
        "del modelo y activa retraining o rollback."
    )
    scenario = st.radio(
        "Escenario de deriva",
        ["Sin deriva (referencia)", "Data drift (población envejecida / IMC mayor)", "Concept drift (cambio de protocolo diagnóstico)"],
        horizontal=True,
    )

    df = get_data()
    reference = df.sample(3000, random_state=42).reset_index(drop=True)

    if scenario.startswith("Data drift"):
        current = simulate_data_drift(reference)
    elif scenario.startswith("Concept drift"):
        current = simulate_concept_drift(reference)
    else:
        current = reference.copy()

    psi_df = compute_psi_all(reference[FEATURES], current[FEATURES])
    psi_df["Estado"] = psi_df["psi"].apply(
        lambda p: "🟢 estable" if p < 0.1 else ("🟡 incipiente" if p < 0.25 else "🔴 significativa")
    )

    # Degradación de métricas si hay deriva.
    model = get_model()
    if scenario == "Sin deriva (referencia)":
        y_true = reference[TARGET]
        y_proba = model.predict_proba(reference[FEATURES])[:, 1]
        note = "Distribución de referencia: modelo con desempeño esperado."
    elif scenario.startswith("Data drift"):
        y_true = reference[TARGET]
        y_proba = model.predict_proba(current[FEATURES])[:, 1]
        note = "El modelo ve datos desplazados; el PSI alerta antes de que caigan las métricas."
    else:
        y_true = current[TARGET]
        y_proba = model.predict_proba(current[FEATURES])[:, 1]
        note = "Cambió la relación riesgo→desenlace; las métricas caen y se activa retraining."

    thr = get_metrics()["threshold"]
    from sklearn.metrics import f1_score, roc_auc_score

    auc = roc_auc_score(y_true, y_proba)
    f1 = f1_score(y_true, (y_proba >= thr).astype(int), zero_division=0)

    c1, c2, c3 = st.columns(3)
    c1.metric("ROC-AUC (escenario)", f"{auc:.3f}")
    c2.metric("F1 (escenario)", f"{f1:.3f}")
    c3.metric("Variables con PSI ≥ 0.25", f"{(psi_df['psi'] >= 0.25).sum()}")

    st.caption(note)

    st.markdown("#### PSI por variable (top 10)")
    st.dataframe(psi_df.head(10), use_container_width=True, hide_index=True)

    st.markdown("### Componentes del plan de MLOps")
    st.markdown(
        """
| Componente | Especificación |
|---|---|
| CI/CD para ML | Pipeline versionado (datos → features → entrenamiento → validación → registro) con *gates* de calidad (AUC/F1 mínimos, tests de equidad). |
| Despliegue | **Canary** para arranques y **A/B testing** entre el modelo candidato y el vigente (métrica norte: recall). |
| Monitoreo | **PSI** para *data drift*, métricas operativas (latencia, disponibilidad) y *concept drift* vía caída de recall en producción. |
| Retraining | Disparadores: PSI > 0.25 o degradación de recall > 5% durante N días → reentrenamiento automático con validación humana. |
| Rollback | Reversión inmediata al modelo vigente si el candidato no supera los *gates* o si las métricas caen bajo el umbral de seguridad. |
"""
    )


def seccion_negocio() -> None:
    section_heading(
        "Modelo de Negocio y Viabilidad Económica", "💼",
        "Proyección financiera a 3 años (TCO, flujo de caja y ROI), escenarios y "
        "Business Model Canvas de PrevIA.",
    )

    st.markdown("### Proyección financiera del escenario base")
    base = compute_tco_roi()
    detalle = pd.DataFrame(base["detalle"]).rename(
        columns={
            "year": "Año",
            "licencias": "Licencias",
            "ingresos": "Ingresos (USD)",
            "costos": "Costos (USD)",
            "flujo_neto": "Flujo neto (USD)",
            "ingresos_acum": "Ingresos acum.",
            "costos_acum": "Costos acum.",
            "flujo_acum": "Flujo acumulado (USD)",
        }
    )
    st.dataframe(detalle, use_container_width=True, hide_index=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("TCO 3 años", f"${base['tco_3y']:,.0f}")
    c2.metric("Ingresos 3 años", f"${base['ingresos_3y']:,.0f}")
    c3.metric("ROI 3 años", f"{base['roi_3y']:.0%}")
    c4.metric("Payback (año)", base["payback_anio"] or "—")
    st.caption(
        f"Ahorro clínico estimado a 3 años (valor para el sistema de salud): "
        f"${base['ahorro_clinico_3y']:,.0f}"
    )

    st.markdown("### Escenarios financieros")
    st.dataframe(
        pd.DataFrame(scenarios_summary()),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("### Simulador interactivo (escenario base)")
    c1, c2, c3 = st.columns(3)
    with c1:
        n1 = st.slider("Licencias Año 1", 10, 200, 40, 5)
        n2 = st.slider("Licencias Año 2", 10, 300, 64, 5)
    with c2:
        n3 = st.slider("Licencias Año 3", 10, 400, 92, 5)
        precio = st.slider("Precio anual por licencia (USD)", 3000, 25000, 12000, 500)
    with c3:
        ahorro = st.slider("Ahorro por identificación temprana (USD/paciente)", 1000, 10000, 4200, 100)
        detecciones = st.slider("Identificaciones adicionales anuales", 50, 2000, 320, 10)

    sim = compute_tco_roi(
        licencias=[n1, n2, n3],
        precio_anual_por_licencia=precio,
        ahorro_por_deteccion=ahorro,
        detecciones_adicionales_anuales=detecciones,
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("TCO 3 años", f"${sim['tco_3y']:,.0f}")
    c2.metric("Flujo neto 3 años", f"${sim['flujo_neto_3y']:,.0f}")
    c3.metric("ROI 3 años", f"{sim['roi_3y']:.0%}")
    c4.metric("Payback (año)", sim["payback_anio"] or "—")

    st.markdown("### Business Model Canvas")
    cols = st.columns(2)
    items = list(BUSINESS_MODEL_CANVAS.items())
    for i, (title, entries) in enumerate(items):
        with cols[i % 2]:
            st.markdown(f"**{title}**")
            for e in entries:
                st.markdown(f"- {e}")
            st.markdown("")


def seccion_etica() -> None:
    section_heading(
        "Marco Ético y de Gobernanza", "⚖️",
        "Riesgos de sesgo, explicabilidad, cumplimiento regulatorio y model card.",
    )
    st.markdown("### Evaluación de riesgos de sesgo")
    st.markdown(
        """
| Riesgo | Mitigación |
|---|---|
| Sesgo demográfico (edad, sexo, ingreso) en los datos de encuesta | Auditoría de equidad por subgrupos, métricas por cohorte, re-muestreo y umbrales diferenciados si se justifica. |
| Sesgo de selección (solo población con acceso a encuesta/telefonía) | Documentación de limitaciones, validación en poblaciones objetivo del cliente. |
| Confusión entre correlación y causalidad (p. ej. ingreso) | Comunicar el modelo como *cribado de riesgo*, nunca como diagnóstico. |
"""
    )
    st.markdown("### Explicabilidad y transparencia")
    st.markdown(
        "- **SHAP por paciente** para explicar cada decisión (ver predictor).\n"
        "- **Model card** público con limitaciones, métricas por subgrupo y casos de uso previstos.\n"
        "- **Human-in-the-loop**: el clínico siempre revisa la recomendación antes de actuar."
    )
    st.markdown("### Cumplimiento regulatorio")
    st.markdown(
        "- **GDPR (UE)**: tratamiento lícito de datos de salud (art. 9), minimización y DPIA. El art. 22 regula decisiones automatizadas, sin implicar un derecho general e incondicional a explicaciones SHAP.\n"
        "- **HIPAA (EE. UU.)**: PHI cifrado, acuerdos BAA, auditoría de accesos.\n"
        "- **Dispositivos médicos**: identificarse como CDSS no exime de regulación; evaluar su aplicabilidad como dispositivo según el mercado.\n"
        "- **Regulación sectorial** según país: el prototipo se etiqueta como herramienta de apoyo a la decisión clínica (CDSS), sujeta a validación clínica antes de uso asistencial."
    )
    st.markdown("### Model Card (resumen)")
    st.markdown(
        f"""
| Campo | Valor |
|---|---|
| Modelo | Gradient boosting (histogramas), 21 features |
| Datos | CDC BRFSS 2015 · 253,680 adultos EE. UU. |
| Tarea | Clasificación binaria de riesgo de diabetes/prediabetes |
| AUC / F1 (test) | {get_metrics()['roc_auc']:.3f} / {get_metrics()['f1']:.3f} |
| Umbral | {get_metrics()['threshold']:.2f} |
| Uso previsto | Cribado de riesgo en población adulta con factores de riesgo |
| Fuera de alcance | No es diagnóstico ni sustituye al médico |
| Limitaciones | Encuesta auto-reportada; sin variables de laboratorio (glucosa/A1c) |
"""
    )


def seccion_roadmap() -> None:
    section_heading(
        "Hoja de Ruta y Conclusiones", "🗺️",
        "Cronograma de ejecución (12-18 meses), riesgos críticos y reflexión final.",
    )
    st.markdown("### Cronograma de ejecución (18 meses)")
    roadmap = [
        ("T1 (meses 1-3)", "Validación de datos y gobernanza", "Adquisición, DPIA, contrato de datos, baseline logístico."),
        ("T2 (meses 4-6)", "MVP del modelo y explicabilidad", "Entrenamiento, SHAP, model card, piloto controlado."),
        ("T3 (meses 7-9)", "Piloto con early adopters", "2-3 clínicas, integración EHR, feedback clínico."),
        ("T4 (meses 10-12)", "MLOps y despliegue", "CI/CD, Canary/A/B, monitoreo de drift, retraining."),
        ("T5 (meses 13-15)", "Escalamiento y expansión", "Nuevos mercados/cohortes, módulo de analítica poblacional."),
        ("T6 (meses 16-18)", "Consolidación y mejora continua", "Revisión regulatoria, retraining, roadmap v2."),
    ]
    for q, title, desc in roadmap:
        st.markdown(f"**{q} · {title}** — {desc}")

    st.markdown("### Riesgos críticos y mitigaciones")
    st.markdown(
        """
| Riesgo | Prob. | Impacto | Mitigación |
|---|---|---|---|
| Baja adopción clínica (desconfianza en IA) | Alta | Alto | Explicabilidad SHAP, human-in-the-loop, co-diseño con clínicos |
| Deriva de datos / protocolos | Media | Alto | Monitoreo PSI + retraining automático + rollback |
| Riesgo regulatorio | Media | Alto | Cumplimiento GDPR/HIPAA, model card, asesoría legal |
| Sesgo en poblaciones | Media | Medio | Auditorías de equidad por subgrupo |
| Dependencia de datos de encuesta | Media | Medio | Combinar con datos de laboratorio del cliente |
"""
    )
    st.markdown("### Reflexión final")
    st.markdown(
        """
PrevIA demuestra que una solución de IA en salud **creíble y ambiciosa** es
posible cuando la arquitectura técnica, la estrategia de negocio y la
gobernanza ética se diseñan juntas. El prototipo usa datos reales, un modelo
cuya ventaja sobre la regresión logística se justifica de forma honesta, y una
capa de explicabilidad que convierte cada predicción en una decisión clínica
auditable. Su impacto proyectado es doble: **mejor salud poblacional**
(identificación temprana del riesgo) y **sostenibilidad económica** (menos
complicaciones y costos).
"""
    )


# --------------------------------------------------------------------------- #
# Navegación
# --------------------------------------------------------------------------- #
PAGES = {
    "📋 Resumen ejecutivo": seccion_resumen,
    "🩺 Predictor interactivo": seccion_predictor,
    "🔬 Explicabilidad global": seccion_explicabilidad,
    "⚙️ MLOps y monitoreo": seccion_mlops,
    "💼 Modelo de negocio": seccion_negocio,
    "⚖️ Ética y gobernanza": seccion_etica,
    "🗺️ Hoja de ruta": seccion_roadmap,
}

with st.sidebar:
    render_logo()
    st.markdown("# PrevIA")
    st.caption("Identificación explicable del riesgo de prediabetes y diabetes")
    st.markdown("---")
    choice = st.radio("Navegación", list(PAGES.keys()))
    st.markdown("---")
    st.caption("Proyecto Integrador · IPL\nPrototipo o Producto Digital")

# Asegurar artefactos antes de renderizar secciones que los requieren.
_ready = METRICS_PATH.exists() and MODEL_PATH.exists()

if not _ready:
    st.error("No se encontraron el modelo ni las métricas. Ejecuta primero: `python train.py`")
else:
    PAGES[choice]()
