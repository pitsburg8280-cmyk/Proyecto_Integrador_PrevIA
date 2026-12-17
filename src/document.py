"""Contenido del documento académico de PrevIA.

El documento sigue la estructura obligatoria del Proyecto Integrador (portada,
introducción, ocho secciones de desarrollo, limitaciones, conclusiones y
referencias en APA 7ª). Se define como una lista de bloques para renderizarlo
tanto a Markdown como a Word (.docx) sin duplicar el texto.

Nota científica: PrevIA es una herramienta experimental de *clasificación* que
identifica indicadores asociados con prediabetes/diabetes presentes en los datos
(condición actual). No predice la aparición futura de la enfermedad (eso
requeriría datos longitudinales) y sus resultados no constituyen un diagnóstico.
"""
from __future__ import annotations

from typing import List, Tuple

# Cada bloque es una tupla (tipo, contenido):
#   ("h1", texto) título de sección
#   ("h2", texto) subtítulo
#   ("p", texto)  párrafo
#   ("bullet", [items]) lista con viñetas
#   ("table", [cabecera, fila1, fila2, ...]) tabla
#   ("refs", [(texto, url), ...]) referencia clicable
#   ("link", (texto, url)) enlace
DOCUMENT: List[Tuple] = []

TITLE = (
    "PrevIA: Sistema inteligente y explicable para la identificación de "
    "indicadores asociados con prediabetes y diabetes mediante aprendizaje "
    "automático"
)

SUBTITLE = "Proyecto Integrador · IPL · Modalidad: Prototipo o Producto Digital"

REPO_URL = "https://github.com/pitsburg8280-cmyk/Proyecto_Integrador_PrevIA"
REPO_LABEL = "Código fuente de PrevIA en GitHub"

# --------------------------------------------------------------------------- #
# Introducción
# --------------------------------------------------------------------------- #
DOCUMENT += [
    ("h1", "Introducción"),
    ("p",
     "La diabetes tipo 2 es una de las enfermedades crónicas de mayor impacto "
     "mundial: afecta a más de 530 millones de adultos y una proporción "
     "significativa de quienes la padecen lo desconoce hasta que aparecen "
     "complicaciones (International Diabetes Federation, 2021). Su progresión "
     "silenciosa convierte el retraso en el reconocimiento de los factores de "
     "riesgo en el principal obstáculo para una intervención preventiva eficaz."),
    ("p",
     "El presente proyecto integrador propone PrevIA, una solución basada en "
     "inteligencia artificial que estima, de forma explicable, el riesgo de que "
     "una persona adulta presente indicadores asociados con prediabetes o "
     "diabetes. PrevIA se construye sobre un dataset público y citado del CDC "
     "(Behavioral Risk Factor Surveillance System, BRFSS 2015) y combina un "
     "modelo de aprendizaje automático con explicabilidad SHAP, un plan de MLOps "
     "y un marco de gobernanza ética. El trabajo se entrega en la modalidad de "
     "prototipo o producto digital: junto al presente documento se incluye una "
     "aplicación interactiva en Streamlit y el código fuente reproducible."),
    ("p",
     "Conviene precisar desde el inicio el alcance científico de la solución. "
     "PrevIA es una herramienta experimental de clasificación: identifica, a "
     "partir de variables observadas, la condición actual de riesgo (prediabetes "
     "o diabetes), tal como está declarada en los datos de encuesta. No predice "
     "la aparición futura de la enfermedad —lo cual exigiría datos "
     "longitudinales— y sus resultados no constituyen un diagnóstico médico. La "
     "detección temprana real, en el sentido de anticipar nuevos casos, "
     "requeriría validación clínica independiente."),
]

# --------------------------------------------------------------------------- #
# 1. Executive Summary
# --------------------------------------------------------------------------- #
DOCUMENT += [
    ("h1", "1. Executive Summary"),
    ("p",
     "PrevIA es una plataforma de inteligencia artificial que estima, de forma "
     "explicable, el riesgo de que una persona adulta presente indicadores "
     "asociados con prediabetes o diabetes, a partir de 21 variables de salud, "
     "demografía y estilo de vida. La diabetes tipo 2 afecta a más de 530 "
     "millones de adultos en el mundo (International Diabetes Federation, 2021) "
     "y su reconocimiento suele llegar tarde, cuando ya existen complicaciones "
     "evitables como retinopatía, nefropatía o enfermedad cardiovascular. El "
     "cribado tradicional depende de visitas periódicas y deja fuera a las "
     "poblaciones con menor acceso al sistema de salud."),
    ("p",
     "La oportunidad de negocio reside en desplazar la identificación del riesgo "
     "desde un evento reactivo hacia una intervención preventiva: cada paciente "
     "señalado oportunamente evita costos asistenciales elevados. Para "
     "aseguradoras y sistemas de salud, PrevIA ofrece una reducción medible del "
     "gasto por complicaciones y una mejora de los indicadores poblacionales de "
     "salud."),
    ("p",
     "La solución se construye sobre un modelo de gradient boosting (basado en "
     "histogramas) entrenado con un dataset público real del CDC (BRFSS 2015, "
     "253,680 adultos), alcanzando un ROC-AUC de 0.827 y una sensibilidad "
     "(recall) de 0.630 en el conjunto de prueba. Su diferenciador central es la "
     "explicabilidad: cada predicción se acompaña de valores SHAP (Lundberg & "
     "Lee, 2017) que explican por qué se clasifica a cada paciente, habilitando "
     "una decisión clínica auditable (human-in-the-loop)."),
    ("p",
     "La ventaja competitiva no se limita al algoritmo, sino a la combinación de "
     "tres capas: (1) un pipeline MLOps maduro con CI/CD, monitoreo de data drift "
     "y concept drift, retraining automatizado y rollback; (2) un marco de "
     "gobernanza ética alineado a la regulación aplicable con model card público; "
     "y (3) un modelo de negocio SaaS B2B con ROI estimado del 103 % a tres años "
     "y payback en el primer año."),
    ("p",
     "Petición de recursos: se solicita un equipo de 6 personas (data science, "
     "MLOps, ingeniería de datos, producto, clínico asesor y compliance) y un "
     "presupuesto de 1,157,600 USD a tres años (TCO) para alcanzar 92 licencias, "
     "validar clínicamente el producto y escalar a nuevos mercados. La tabla "
     "financiera anual y los escenarios se detallan en la sección 2.4."),
]

# --------------------------------------------------------------------------- #
# 2. Análisis de la oportunidad y viabilidad
# --------------------------------------------------------------------------- #
DOCUMENT += [
    ("h1", "2. Análisis de la Oportunidad y Viabilidad"),
    ("h2", "2.1 Problema de negocio y social"),
    ("p",
     "La diabetes tipo 2 es una enfermedad crónica de progresión silenciosa: una "
     "parte importante de los afectados desconoce su condición hasta que aparecen "
     "complicaciones. El reconocimiento tardío encarece el tratamiento y "
     "deteriora la calidad de vida. El problema que PrevIA ataca es, por tanto, "
     "doble: un problema social (morbilidad evitable) y un problema económico "
     "(gasto asistencial prevenible)."),
    ("h2", "2.2 Análisis del mercado objetivo"),
    ("p",
     "El mercado objetivo primario son las aseguradoras de salud y los sistemas de "
     "salud privados, seguidos de los programas corporativos de bienestar. La "
     "propuesta de valor es cuantificable: el costo evitado por complicación de "
     "diabetes se estima en miles de dólares por paciente y año, lo que justifica "
     "una disposición a pagar por licencia anual (ver sección 6)."),
    ("h2", "2.3 Viabilidad técnica"),
    ("bullet", [
        "Disponibilidad de datos: existen fuentes públicas y citables de gran "
        "volumen (CDC BRFSS, 253,680 registros) que permiten un primer modelo "
        "sólido; la integración posterior con datos del cliente (laboratorio, "
        "historia clínica) mejora la precisión.",
        "Estado del arte algorítmico: los modelos de conjuntos de árboles "
        "(Breiman, 2001) y el gradient boosting basado en histogramas son el "
        "estándar de facto para datos tabulares clínicos; SHAP (Lundberg & Lee, "
        "2017) es el método consolidado de explicabilidad.",
    ]),
    ("h2", "2.4 Viabilidad económica (TCO y ROI a 3 años)"),
    ("p",
     "La proyección financiera del escenario base es la siguiente: 40 licencias el "
     "primer año, 64 el segundo y 92 el tercero, a un precio anual de 12,000 USD "
     "por licencia. Los costos fijos anuales ascienden a 363,000 USD (equipo, "
     "infraestructura, datos, cumplimiento y ventas), más 350 USD por licencia de "
     "soporte."),
    ("table", [
        ["Año", "Licencias", "Ingresos (USD)", "Costos (USD)", "Flujo neto (USD)", "Flujo acumulado (USD)"],
        ["1", "40", "480,000", "377,000", "103,000", "103,000"],
        ["2", "64", "768,000", "385,400", "382,600", "485,600"],
        ["3", "92", "1,104,000", "395,200", "708,800", "1,194,400"],
        ["Total", "—", "2,352,000", "1,157,600", "1,194,400", "—"],
    ]),
    ("p",
     "El costo total de propiedad (TCO) a tres años es de 1,157,600 USD y el ROI "
     "acumulado es del 103 %, con punto de equilibrio (payback) en el primer año. "
     "El valor clínico evitado para el cliente (ahorro por detección temprana) se "
     "estima en 6.45 millones de USD a tres años, lo que refuerza la "
     "sostenibilidad de la propuesta."),
    ("h2", "2.5 Escenarios financieros"),
    ("table", [
        ["Escenario", "Licencias (Año 3)", "Ingresos 3 años (USD)", "TCO 3 años (USD)", "Flujo neto 3 años (USD)", "ROI", "Payback"],
        ["Optimista", "140", "3,900,000", "1,194,000", "2,706,000", "227 %", "Año 1"],
        ["Base", "92", "2,352,000", "1,157,600", "1,194,400", "103 %", "Año 1"],
        ["Pesimista", "45", "970,000", "1,245,430", "-275,430", "-22 %", "—"],
    ]),
    ("p",
     "El escenario pesimista (adopción lenta y mayores costos) arroja un ROI "
     "negativo, lo que evidencia la necesidad de capital inicial y de un plan de "
     "mitigación comercial agresivo antes de comprometer recursos."),
    ("h2", "2.6 Viabilidad ética y regulatoria inicial"),
    ("p",
     "El tratamiento de datos de salud obliga a cumplir el Reglamento General de "
     "Protección de Datos (European Parliament and Council of the European Union, "
     "2016) en la UE y/o HIPAA en EE. UU. El prototipo se posiciona como "
     "herramienta de apoyo a la decisión clínica (CDSS), no como diagnóstico "
     "autónomo, y su adopción exige validación clínica antes del uso asistencial. "
     "La explicabilidad SHAP y el model card mitigan los riesgos de opacidad y "
     "sesgo (ver sección 7)."),
]

# --------------------------------------------------------------------------- #
# 3. Arquitectura de la solución
# --------------------------------------------------------------------------- #
DOCUMENT += [
    ("h1", "3. Arquitectura de la Solución"),
    ("p",
     "La arquitectura de PrevIA se presenta en dos niveles: lo que está "
     "efectivamente implementado en el prototipo y la arquitectura empresarial "
     "objetivo. Esta distinción es esencial para no atribuir al prototipo "
     "componentes que solo están propuestos. El diagrama completo se incluye como "
     "material de apoyo (assets/arquitectura.png)."),
    ("h2", "3.1 Arquitectura implementada en el prototipo"),
    ("bullet", [
        "Ingesta y preparación: descarga del dataset CDC/UCI (ucimlrepo) y cacheo "
        "en CSV.",
        "Entrenamiento y validación: pipeline en Python/scikit-learn con "
        "HistGradientBoostingClassifier y calibración de umbral.",
        "Explicabilidad: cálculo de valores SHAP globales y por paciente.",
        "Aplicación: interfaz Streamlit con predictor interactivo y visualización.",
    ]),
    ("h2", "3.2 Arquitectura empresarial propuesta"),
    ("table", [
        ["Etapa", "Componente", "Tecnología", "Justificación"],
        ["Ingesta", "Conectores EHR/API, batch", "Airbyte / Kafka", "Unifica fuentes heterogéneas con baja latencia"],
        ["Almacenamiento", "Data lake + feature store", "S3/Delta Lake + Feast", "Reproducibilidad y versionado de features"],
        ["Procesamiento", "Limpieza + feature engineering", "Spark / dbt", "Escalabilidad y trazabilidad de transformaciones"],
        ["Modelado", "Entrenamiento y validación", "scikit-learn / MLflow", "Reproducibilidad y registro de experimentos"],
        ["Serving", "Inferencia en tiempo real", "FastAPI + contenedores", "Latencia baja y despliegue versionado"],
        ["Consumo", "Dashboard clínico + alertas", "Streamlit / integración EHR", "Experiencia clínica y accionabilidad"],
    ]),
    ("h2", "3.3 Decisiones arquitectónicas críticas"),
    ("bullet", [
        "Cloud vs. edge: se elige cloud por la necesidad de escala, cumplimiento "
        "centralizado y actualización continua del modelo; edge queda como opción "
        "futura para entornos sin conectividad.",
        "Batch vs. real-time: batch para el entrenamiento y el scoring poblacional "
        "nocturno; real-time para la predicción individual en la consulta clínica.",
        "Microservicios vs. monolito: microservicios para aislar ingesta, scoring y "
        "monitoreo, permitiendo escalar y desplegar cada pieza de forma independiente.",
    ]),
]

# --------------------------------------------------------------------------- #
# 4. Estrategia de datos y desarrollo del modelo
# --------------------------------------------------------------------------- #
DOCUMENT += [
    ("h1", "4. Estrategia de Datos y Desarrollo del Modelo"),
    ("h2", "4.1 Dataset requerido"),
    ("p",
     "Se utiliza el dataset público CDC Diabetes Health Indicators (BRFSS 2015) "
     "del repositorio UCI (id 891), con 253,680 registros y 21 variables "
     "predictoras: presión arterial alta, colesterol alto, chequeo de colesterol, "
     "IMC, tabaquismo, ACV, enfermedad cardíaca, actividad física, consumo de "
     "frutas/verduras, consumo de alcohol, cobertura de salud, barreras económicas, "
     "salud general, salud mental/física, dificultad para caminar, sexo, edad, "
     "educación e ingreso. El desenlace es binario: prediabetes o diabetes "
     "(prevalencia del 13.9 %)."),
    ("h2", "4.2 Adquisición y gobernanza"),
    ("bullet", [
        "Fuente primaria: encuesta pública CDC (citada en APA).",
        "Gobernanza: diccionario de datos, linaje de versiones, control de acceso "
        "y evaluación de impacto de protección de datos (DPIA).",
        "Los datos son anonimizados (sin identificadores directos), pero se "
        "consideran sensibles por incluir sexo, ingreso y educación.",
    ]),
    ("h2", "4.3 Pipeline de preprocesamiento"),
    ("p",
     "El pipeline es determinista y reproducible: estratificación del desenlace en "
     "particiones de entrenamiento/validación/prueba (60/15/25 %), manejo de "
     "valores atípicos de IMC y preservación de las escalas originales (los "
     "árboles no requieren escalado)."),
    ("h2", "4.4 Selección del algoritmo con justificación comparativa"),
    ("p",
     "Se comparó el gradient boosting (HistGradientBoostingClassifier) contra una "
     "regresión logística de referencia. Los resultados sobre el conjunto de prueba "
     "(umbral calibrado en validación) muestran que el gradient boosting mejora la "
     "sensibilidad (0.630 frente a 0.607) y el F1 (0.466 frente a 0.456), con un "
     "ROC-AUC de 0.827 frente a 0.819. Esta ventaja, aunque moderada en "
     "discriminación, es coherente con la evidencia: Christodoulou et al. (2019) "
     "documentaron que los modelos de ML rara vez superan ampliamente a la "
     "regresión logística en datos clínicos tabulares. Se elige el gradient "
     "boosting por su capacidad de capturar interacciones de forma automática, su "
     "sensibilidad en el punto de operación clínico y su compatibilidad nativa con "
     "SHAP (Lundberg & Lee, 2017)."),
    ("h2", "4.5 Validación y métricas de éxito"),
    ("bullet", [
        "Validación: partición hold-out estratificada + calibración del umbral "
        "maximizando F1 en el set de validación.",
        "Métricas técnicas: ROC-AUC, recall (sensibilidad), precisión, F1 y matriz "
        "de confusión.",
        "KPIs de negocio vinculados: número de identificaciones de riesgo, costo "
        "evitado por complicaciones, y reducción del gasto asistencial por paciente.",
    ]),
]

# --------------------------------------------------------------------------- #
# 5. Plan de MLOps y despliegue
# --------------------------------------------------------------------------- #
DOCUMENT += [
    ("h1", "5. Plan de MLOps y Despliegue"),
    ("h2", "5.1 Pipeline CI/CD para ML"),
    ("p",
     "El pipeline versiona datos, features, código y modelo. Cada cambio dispara "
     "entrenamiento y validación automática; los gates de calidad (ROC-AUC y F1 "
     "mínimos, pruebas de equidad por subgrupo) bloquean el despliegue si no se "
     "cumplen. El modelo aprobado se registra en un model registry (MLflow)."),
    ("h2", "5.2 Estrategia de despliegue"),
    ("bullet", [
        "Canary: se libera el modelo candidato a un porcentaje pequeño del tráfico "
        "antes del despliegue total.",
        "A/B testing: comparación del modelo candidato contra el vigente usando "
        "como métrica norte el recall.",
    ]),
    ("h2", "5.3 Monitoreo"),
    ("bullet", [
        "Data drift: se calcula el PSI (Population Stability Index) por variable; "
        "PSI > 0.25 indica deriva significativa.",
        "Concept drift: se detecta por caída sostenida del recall en producción.",
        "Monitoreo operativo: latencia, disponibilidad y tasa de errores de la API.",
    ]),
    ("h2", "5.4 Retraining y rollback"),
    ("p",
     "El retraining se dispara cuando el PSI supera 0.25 o el recall cae más de un "
     "5 % durante 14 días consecutivos (periodo a calibrar durante el piloto). El "
     "nuevo modelo pasa por los mismos gates antes de sustituir al vigente. El "
     "rollback es inmediato: si el candidato no supera la validación o degrada las "
     "métricas, se revierte al modelo anterior sin interrupción del servicio."),
]

# --------------------------------------------------------------------------- #
# 6. Estrategia de lanzamiento y modelo de negocio
# --------------------------------------------------------------------------- #
DOCUMENT += [
    ("h1", "6. Estrategia de Lanzamiento y Modelo de Negocio"),
    ("h2", "6.1 Business Model Canvas (resumen)"),
    ("table", [
        ["Bloque", "Contenido"],
        ["Segmentos", "Aseguradoras, sistemas de salud, programas corporativos de bienestar"],
        ["Propuesta de valor", "Identificación explicable de riesgo, reducción de costos, trazabilidad ética"],
        ["Canales", "Venta directa B2B, alianzas, API integrable a EHR"],
        ["Relación", "Implementación, soporte clínico, comunidad de early adopters"],
        ["Ingresos", "Suscripción SaaS por licencia, implementación, módulo premium"],
        ["Recursos clave", "Dataset clínico, equipo de data science/MLOps, cloud conforme"],
        ["Actividades clave", "Ingeniería de datos, entrenamiento/validación, cumplimiento"],
        ["Socios clave", "Proveedores de datos, cloud (HIPAA/GDPR), sociedades médicas"],
        ["Costos", "Talento, computación, cumplimiento, ventas y marketing"],
    ]),
    ("h2", "6.2 Estrategia de adopción del mercado"),
    ("p",
     "La adopción sigue un modelo de confianza: se comienza con un piloto "
     "controlado en 2-3 clínicas aliadas, se co-diseña con los clínicos y se "
     "publican resultados antes de escalar. La explicabilidad SHAP es el argumento "
     "central para vencer la desconfianza clínica."),
    ("h2", "6.3 Plan de go-to-market (fases)"),
    ("bullet", [
        "Pilot (meses 1-6): validación clínica, integración EHR, feedback.",
        "Early adopters (meses 6-12): primeros contratos, métricas de referencia, "
        "casos de éxito publicables.",
        "Escalamiento (meses 12-18): expansión a nuevos mercados y módulo de "
        "analítica poblacional.",
    ]),
    ("h2", "6.4 Moats competitivos"),
    ("bullet", [
        "Datos y evidencia clínica acumulada (difíciles de replicar).",
        "Confianza regulatoria y model card público.",
        "Integración profunda con el flujo clínico y human-in-the-loop.",
    ]),
]

# --------------------------------------------------------------------------- #
# 7. Marco ético y de gobernanza
# --------------------------------------------------------------------------- #
DOCUMENT += [
    ("h1", "7. Marco Ético y de Gobernanza"),
    ("h2", "7.1 Riesgos de sesgo"),
    ("p",
     "Se identifican sesgos demográficos (edad, sexo, ingreso) y de selección "
     "(población con acceso a encuesta). La mitigación incluye auditorías de "
     "equidad por subgrupo, métricas por cohorte y documentación de limitaciones. "
     "El modelo se comunica como identificación de riesgo, nunca como diagnóstico."),
    ("h2", "7.2 Explicabilidad y transparencia"),
    ("bullet", [
        "SHAP por paciente para explicar cada decisión (Lundberg & Lee, 2017).",
        "Model card público con métricas, limitaciones y usos previstos.",
        "Human-in-the-loop: el clínico revisa la recomendación antes de actuar.",
    ]),
    ("h2", "7.3 Cumplimiento regulatorio"),
    ("bullet", [
        "GDPR (UE): tratamiento lícito de datos de salud (art. 9), minimización y "
        "DPIA. El artículo 22 establece garantías para decisiones automatizadas, "
        "sin implicar un derecho general e incondicional a explicaciones SHAP "
        "(European Parliament and Council of the European Union, 2016).",
        "HIPAA (EE. UU.): cifrado de PHI, acuerdos BAA y auditoría de accesos.",
        "Dispositivos médicos: identificarse como CDSS no exime de regulación; la "
        "aplicabilidad como dispositivo debe evaluarse según el mercado.",
    ]),
    ("h2", "7.4 Model card"),
    ("p",
     "Se propone un model card público que documente: modelo y datos, tarea, "
     "métricas (AUC/F1), umbral de decisión, uso previsto, fuera de alcance y "
     "limitaciones (encuesta auto-reportada, sin variables de laboratorio)."),
]

# --------------------------------------------------------------------------- #
# 8. Hoja de ruta y conclusiones
# --------------------------------------------------------------------------- #
DOCUMENT += [
    ("h1", "8. Hoja de Ruta y Conclusiones"),
    ("h2", "8.1 Cronograma de ejecución (18 meses)"),
    ("table", [
        ["Trimestre", "Meses", "Objetivo", "Entregable"],
        ["T1", "1-3", "Validación de datos y gobernanza", "DPIA, contrato de datos, baseline logístico"],
        ["T2", "4-6", "MVP del modelo y explicabilidad", "Modelo, SHAP, model card, piloto controlado"],
        ["T3", "7-9", "Piloto con early adopters", "Integración EHR, feedback clínico"],
        ["T4", "10-12", "MLOps y despliegue", "CI/CD, Canary/A/B, monitoreo de drift"],
        ["T5", "13-15", "Escalamiento", "Nuevos mercados, analítica poblacional"],
        ["T6", "16-18", "Consolidación y mejora continua", "Revisión regulatoria, retraining, roadmap v2"],
    ]),
    ("h2", "8.2 Riesgos críticos y mitigaciones"),
    ("table", [
        ["Riesgo", "Mitigación"],
        ["Baja adopción clínica", "Explicabilidad, human-in-the-loop, co-diseño"],
        ["Deriva de datos", "Monitoreo PSI + retraining + rollback"],
        ["Riesgo regulatorio", "Cumplimiento GDPR/HIPAA, model card, asesoría legal"],
        ["Sesgo poblacional", "Auditorías de equidad por subgrupo"],
        ["Dependencia de encuesta", "Combinar con datos de laboratorio del cliente"],
    ]),
    ("h2", "8.3 Reflexión final"),
    ("p",
     "PrevIA demuestra que una solución de IA en salud creíble y ambiciosa es "
     "posible cuando la arquitectura técnica, la estrategia de negocio y la "
     "gobernanza ética se diseñan de forma integrada. El prototipo usa datos "
     "reales, un modelo cuya ventaja sobre la regresión logística se justifica con "
     "honestidad metodológica, y una capa de explicabilidad que convierte cada "
     "predicción en una decisión clínica auditable. Su impacto proyectado es "
     "doble: mejor salud poblacional por identificación temprana del riesgo y "
     "sostenibilidad económica por reducción de complicaciones y costos."),
]

# --------------------------------------------------------------------------- #
# 9. Limitaciones y validez científica del modelo
# --------------------------------------------------------------------------- #
DOCUMENT += [
    ("h1", "9. Limitaciones y Validez Científica del Modelo"),
    ("p",
     "Este apartado documenta, de forma transparente y conforme a la guía "
     "TRIPOD+AI (Collins et al., 2024), los límites del modelo y las evidencias "
     "que sustentan sus métricas."),
    ("h2", "9.1 Evidencia experimental"),
    ("p",
     "Las métricas provienen de una ejecución reproducible del pipeline "
     "entrenamiento/validación/prueba. La matriz de confusión sobre el conjunto "
     "de prueba (50,737 casos, umbral 0.64) es la siguiente:"),
    ("table", [
        ["", "Predijo negativo", "Predijo positivo"],
        ["Real negativo", "36,060", "7,608"],
        ["Real positivo", "2,612", "4,457"],
    ]),
    ("h2", "9.2 Análisis de falsos negativos"),
    ("p",
     "El recall de 0.630 implica que el modelo identifica el 63 % de los casos "
     "positivos y deja sin señalar el 37 % restante (2,612 falsos negativos). En "
     "un contexto de salud, esta limitación es relevante: el modelo debe "
     "interpretarse como un tamizaje de apoyo que reduce el subdiagnóstico, no "
     "como un sustituto de la evaluación clínica. La calibración del umbral "
     "permite priorizar sensibilidad (recall) a costa de precisión según la "
     "política clínica del cliente."),
    ("h2", "9.3 Limitaciones metodológicas"),
    ("bullet", [
        "Datos transversales auto-reportados (encuesta): sujetos a sesgo de "
        "recuerdo y sin variables de laboratorio (glucosa, HbA1c).",
        "El desenlace binario agrupa prediabetes y diabetes; no distingue grados "
        "de severidad.",
        "El modelo clasifica la condición actual, no predice incidencia futura "
        "(requiere datos longitudinales).",
        "La población de la encuesta (adultos de EE. UU.) limita la "
        "generalización a otros contextos; se requiere validación externa.",
    ]),
    ("h2", "9.4 Requisitos previos a una aplicación clínica"),
    ("bullet", [
        "Validación clínica independiente en la población objetivo.",
        "Evaluación de calibración de probabilidades y equidad por subgrupos.",
        "Determinación de la aplicabilidad regulatoria (¿dispositivo médico?).",
        "Definición de flujo de supervisión humana efectiva.",
    ]),
]

# --------------------------------------------------------------------------- #
# Referencias (APA 7ª)
# --------------------------------------------------------------------------- #
DOCUMENT += [
    ("h1", "Referencias"),
    ("p", "Formato APA, séptima edición. Las referencias son enlaces activos: "
          "haz clic sobre cada una para abrir la fuente original."),
    ("refs", [
        (
            "CDC Diabetes Health Indicators [Dataset]. (2017). UCI Machine Learning "
            "Repository. https://doi.org/10.24432/C53919",
            "https://doi.org/10.24432/C53919",
        ),
        (
            "Christodoulou, E., Ma, J., Collins, G. S., Steyerberg, E. W., Verbakel, "
            "J. Y., & Van Calster, B. (2019). A systematic review shows no performance "
            "benefit of machine learning over logistic regression for clinical "
            "prediction models. Journal of Clinical Epidemiology, 110, 12–22. "
            "https://doi.org/10.1016/j.jclinepi.2019.02.004",
            "https://doi.org/10.1016/j.jclinepi.2019.02.004",
        ),
        (
            "Collins, G. S., Moons, K. G. M., Dhiman, P., Riley, R. D., Beam, A. L., "
            "Van Calster, B., Ghassemi, M., & Logullo, P. (2024). TRIPOD+AI "
            "statement: Updated guidance for reporting clinical prediction models "
            "that use regression or machine learning methods. BMJ, 385, e078378. "
            "https://doi.org/10.1136/bmj-2023-078378",
            "https://doi.org/10.1136/bmj-2023-078378",
        ),
        (
            "European Parliament and Council of the European Union. (2016). "
            "Regulation (EU) 2016/679 of the European Parliament and of the Council "
            "of 27 April 2016 on the protection of natural persons with regard to "
            "the processing of personal data and on the free movement of such data "
            "(General Data Protection Regulation). Official Journal of the European "
            "Union, L119, 1–88. https://eur-lex.europa.eu/eli/reg/2016/679/oj",
            "https://eur-lex.europa.eu/eli/reg/2016/679/oj",
        ),
        (
            "International Diabetes Federation. (2021). IDF Diabetes Atlas (10th ed.). "
            "https://diabetesatlas.org",
            "https://diabetesatlas.org",
        ),
        (
            "Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting "
            "model predictions. Advances in Neural Information Processing Systems, 30, "
            "4765–4774.",
            "https://proceedings.neurips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html",
        ),
        (
            "Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5–32. "
            "https://doi.org/10.1023/A:1010933404324",
            "https://doi.org/10.1023/A:1010933404324",
        ),
    ]),
    ("h2", "Repositorio del proyecto"),
    ("link", (REPO_LABEL, REPO_URL)),
]
