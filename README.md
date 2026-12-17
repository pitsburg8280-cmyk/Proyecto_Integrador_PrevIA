# PrevIA · Identificación explicable del riesgo de prediabetes y diabetes

Proyecto Integrador IPL — **Modalidad: Prototipo o Producto Digital**.

PrevIA es un sistema de inteligencia artificial que estima, de forma explicable,
el riesgo de que una persona adulta presente indicadores asociados con
prediabetes o diabetes, a partir de 21 variables de salud, demografía y estilo
de vida, con explicabilidad SHAP por paciente. El modelo se entrena con el
dataset real **CDC Diabetes Health Indicators** (BRFSS 2015, 253,680 adultos;
UCI id 891, DOI `10.24432/C53919`).

> PrevIA es una herramienta experimental de *clasificación de riesgo*: identifica
> la condición actual declarada en los datos, no predice la aparición futura de
> la enfermedad, y sus resultados no constituyen un diagnóstico médico.

## Entregables

| Entregable | Archivo |
|---|---|
| Documento académico (Word, con portada) | `docs/Proyecto_Integrador_PrevIA.docx` |
| Documento en Markdown | `docs/proyecto_integrador.md` |
| Aplicación interactiva (prototipo) | `app.py` (Streamlit) |
| Diagrama de arquitectura | `assets/arquitectura.png` |
| Modelo entrenado + métricas | `models/modelo_previa.joblib`, `models/metricas.json` |

## Requisitos

- Python 3.10 o superior.

## Instalación

```powershell
python -m pip install -r requirements.txt
```

> Nota: `ucimlrepo` se usa solo para descargar el dataset la primera vez; luego
> el CSV queda cacheado en `data/` y el proyecto funciona offline.

## Entrenamiento

```powershell
python train.py
```

Esto descarga el dataset real, entrena el baseline (regresión logística) y el
modelo principal (gradient boosting), calibra el umbral, calcula SHAP y guarda
el modelo y las métricas en `models/`.

Resultados sobre el conjunto de prueba (umbral calibrado):

| Modelo | ROC-AUC | Recall | F1 |
|---|---|---|---|
| Regresión logística | 0.819 | 0.607 | 0.456 |
| Gradient boosting (PrevIA) | **0.827** | **0.630** | **0.466** |

## Ejecutar la aplicación

```powershell
streamlit run app.py
```

Abre `http://localhost:8501`. La app tiene 7 secciones: resumen ejecutivo,
predictor interactivo, explicabilidad global, MLOps/monitoreo, modelo de
negocio, ética/gobernanza y hoja de ruta.

## Regenerar el documento

```powershell
python build_doc.py
```

Genera `docs/Proyecto_Integrador_PrevIA.docx` (con portada del IPL) y
`docs/proyecto_integrador.md`.

## Prueba de humo

```powershell
python test_app.py
```

Recorre todas las páginas de la app y detecta excepciones de runtime.

## Estructura

```
Proyecto_Integrador_IPL/
├── app.py                 # Aplicación Streamlit
├── train.py               # Pipeline de entrenamiento
├── build_doc.py           # Generador del documento (.docx/.md)
├── test_app.py            # Prueba de humo (AppTest)
├── requirements.txt
├── src/
│   ├── config.py          # Rutas, variables y metadatos
│   ├── data.py            # Carga del dataset real (CDC/UCI)
│   ├── model.py           # Entrenamiento y evaluación
│   ├── explain.py         # Explicabilidad SHAP
│   ├── drift.py           # Monitoreo de drift (PSI)
│   ├── business.py        # TCO/ROI y Business Model Canvas
│   ├── diagrams.py        # Diagrama de arquitectura
│   └── document.py        # Contenido del documento académico
├── data/                  # Dataset cacheado (se genera)
├── models/                # Modelo y métricas (se generan)
├── assets/                # Diagramas generados
└── docs/                  # Documentos entregables
```

## Justificación metodológica

El gradient boosting supera a la regresión logística en el punto de operación
clínico (recall/F1), aunque la diferencia en ROC-AUC es moderada. Esto es
coherente con Christodoulou et al. (2019), que mostraron que los modelos de ML
rara vez superan ampliamente a la regresión logística en datos clínicos
tabulares. Se elige el gradient boosting por su sensibilidad, la captura
automática de interacciones y su compatibilidad nativa con SHAP.

## Nota ética

PrevIA es una herramienta de **apoyo a la decisión clínica (CDSS)**, no un
diagnóstico autónomo. Toda recomendación debe ser revisada por un profesional
de la salud (human-in-the-loop).
