"""Configuración central del proyecto PrevIA.

PrevIA es una plataforma de predicción temprana del riesgo de diabetes tipo 2
para sistemas de salud y aseguradoras. Este módulo define rutas, constantes y
metadatos de las variables del modelo.
"""
import os
from pathlib import Path

# Evita el warning de loky al no poder detectar cores físicos en Windows.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"
DOCS_DIR = BASE_DIR / "docs"

RAW_DATA_PATH = DATA_DIR / "cdc_diabetes_health_indicators.csv"
MODEL_PATH = MODELS_DIR / "modelo_previa.joblib"
METRICS_PATH = MODELS_DIR / "metricas.json"
SHAP_MATRIX_PATH = MODELS_DIR / "shap_values.npy"

RANDOM_SEED = 42
TEST_SIZE = 0.20

TARGET = "Diabetes_binary"

# Variables predictoras del dataset real CDC Diabetes Health Indicators (UCI id 891).
# Fuente: Behavioral Risk Factor Surveillance System (BRFSS) 2015, CDC (EE.UU.).
# DOI: 10.24432/C53919
FEATURES = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "BMI",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "Fruits",
    "Veggies",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "DiffWalk",
    "Sex",
    "Age",
    "Education",
    "Income",
]

# Códigos de la variable Age en BRFSS 2015 (13 tramos de edad).
AGE_LABELS = {
    1: "18-24", 2: "25-29", 3: "30-34", 4: "35-39", 5: "40-44", 6: "45-49",
    7: "50-54", 8: "55-59", 9: "60-64", 10: "65-69", 11: "70-74", 12: "75-79",
    13: "80+",
}

# Metadatos para la interfaz: etiqueta legible, rango y ayuda.
FEATURE_INFO = {
    "HighBP": {"label": "Presión arterial alta", "min": 0, "max": 1, "step": 1, "help": "0 = no, 1 = sí."},
    "HighChol": {"label": "Colesterol alto", "min": 0, "max": 1, "step": 1, "help": "0 = no, 1 = sí."},
    "CholCheck": {"label": "Chequeo de colesterol (últ. 5 años)", "min": 0, "max": 1, "step": 1, "help": "0 = no, 1 = sí."},
    "BMI": {"label": "Índice de masa corporal (IMC)", "min": 12, "max": 98, "step": 1, "help": "Peso (kg) / estatura² (m²)."},
    "Smoker": {"label": "Fumador", "min": 0, "max": 1, "step": 1, "help": "0 = no, 1 = sí."},
    "Stroke": {"label": "Antecedente de ACV", "min": 0, "max": 1, "step": 1, "help": "0 = no, 1 = sí."},
    "HeartDiseaseorAttack": {"label": "Enf. cardíaca o infarto", "min": 0, "max": 1, "step": 1, "help": "0 = no, 1 = sí."},
    "PhysActivity": {"label": "Actividad física (últ. 30 días)", "min": 0, "max": 1, "step": 1, "help": "0 = no, 1 = sí."},
    "Fruits": {"label": "Consume fruta a diario", "min": 0, "max": 1, "step": 1, "help": "0 = no, 1 = sí."},
    "Veggies": {"label": "Consume verdura a diario", "min": 0, "max": 1, "step": 1, "help": "0 = no, 1 = sí."},
    "HvyAlcoholConsump": {"label": "Consumo alto de alcohol", "min": 0, "max": 1, "step": 1, "help": "0 = no, 1 = sí."},
    "AnyHealthcare": {"label": "Tiene cobertura de salud", "min": 0, "max": 1, "step": 1, "help": "0 = no, 1 = sí."},
    "NoDocbcCost": {"label": "No vio al médico por costo", "min": 0, "max": 1, "step": 1, "help": "0 = no, 1 = sí."},
    "GenHlth": {"label": "Salud general (1-5)", "min": 1, "max": 5, "step": 1, "help": "1 = excelente … 5 = mala."},
    "MentHlth": {"label": "Días mala salud mental (últ. 30)", "min": 0, "max": 30, "step": 1, "help": "Días reportados."},
    "PhysHlth": {"label": "Días mala salud física (últ. 30)", "min": 0, "max": 30, "step": 1, "help": "Días reportados."},
    "DiffWalk": {"label": "Dificultad para caminar", "min": 0, "max": 1, "step": 1, "help": "0 = no, 1 = sí."},
    "Sex": {"label": "Sexo", "min": 0, "max": 1, "step": 1, "help": "0 = femenino, 1 = masculino."},
    "Age": {"label": "Edad (tramo 1-13)", "min": 1, "max": 13, "step": 1, "help": "Código BRFSS: 1 = 18-24 … 13 = 80+."},
    "Education": {"label": "Nivel educativo (1-6)", "min": 1, "max": 6, "step": 1, "help": "1 = sin secundaria … 6 = posgrado."},
    "Income": {"label": "Nivel de ingreso (1-8)", "min": 1, "max": 8, "step": 1, "help": "Escala CDC: 1 = menor … 8 = mayor."},
}

# Umbral de decisión clínica por defecto (se recalibra en entrenamiento).
DEFAULT_THRESHOLD = 0.5
