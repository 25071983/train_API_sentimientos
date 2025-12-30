import numpy as np
import pandas as pd
import os
import joblib
from datetime import datetime
#import gradio as gr

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# -----------------------
# CONFIGURACIÓN DE RUTAS
# -----------------------

BASE_PATH_INPUT = './input/'
DATASET_PRINCIPAL = BASE_PATH_INPUT + 'dataset_modelado_sentimiento.csv'
DATASET_FEEDBACK = BASE_PATH_INPUT + 'consultas_recolectadas.csv'
BASE_PATH_OUTPUT = './output/'
MODEL_PATH = BASE_PATH_OUTPUT + 'modelo_final.pkl'
VECT_PATH = BASE_PATH_OUTPUT + 'vectorizador_final.pkl'

# --------------------------------------------
# CARGA Y UNIFICACIÓN DE DATOS
# --------------------------------------------
def cargar_datos_unificados():
    df_base = pd.read_csv(DATASET_PRINCIPAL)
    if 'Frase' in df_base.columns:
        df_base.rename(columns={'Frase': 'clean_text', 'Etiqueta': 'y'}, inplace=True)

    if os.path.exists(DATASET_FEEDBACK):
        df_feedback = pd.read_csv(DATASET_FEEDBACK)
        df_feedback_clean = df_feedback[['clean_text', 'y']]
        df_unificado = pd.concat([df_base, df_feedback_clean], ignore_index=True)
        print(f"✅ Entrenando con {len(df_base)} base + {len(df_feedback)} correcciones nuevas.")
    else:
        df_unificado = df_base

    df_unificado.dropna(subset=['clean_text', 'y'], inplace=True)
    df_unificado['y'] = df_unificado['y'].astype(int)
    return df_unificado

df = cargar_datos_unificados()

# -----------------------------------
# ENTRENAMIENTO OPTIMIZADO
# -----------------------------------
X = df['clean_text'].fillna('')
y = df['y']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

stop_words_es = [
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "en", "con", "para", "por",
    "sobre", "entre", "y", "o", "que", "porque", "como", "cuando", "donde", "a", "al", "del",
    "es", "son", "fue", "eran", "ser", "estar", "tener", "hay", "esta", "está", "sido", "ir", "va",
    "yo", "tu", "él", "ella", "nosotros", "ustedes", "ellos", "mi", "mis", "su", "sus", "me", "se", "le",
    "sevilla", "hotel", "hostal", "alojamiento", "estancia", "noche", "noches",
    "habitación", "habitacion", "camas", "cama", "baño", "desayuno", "ubicación",
    "situación", "precio", "check", "in", "out", "personal", "cliente", "recepción"
]

vectorizer = TfidfVectorizer(stop_words=stop_words_es, ngram_range=(1, 2), max_df=0.9, min_df=5, lowercase=True, sublinear_tf=True)
X_train_vec = vectorizer.fit_transform(X_train)
model = LogisticRegression(solver='liblinear', random_state=42)
model.fit(X_train_vec, y_train)

joblib.dump(model, MODEL_PATH)
joblib.dump(vectorizer, VECT_PATH)

# ------------------------------------------------
# LÓGICA DE LA MÁSCARA (CON AUTO-APRENDIZAJE)
# ------------------------------------------------

def predecir_y_notificar(texto):
    if not texto.strip():
        return {}, "⚠️ Por favor, escribe una opinión primero."

    vec = vectorizer.transform([texto])
    prob_pos = float(model.predict_proba(vec)[0][1])
    dict_grafico = {"POSITIVO 😊 ✅": prob_pos, "NEGATIVO 😟 ❌": 1 - prob_pos}

    etiqueta = 1 if prob_pos > 0.5 else 0
    nuevo_dato = pd.DataFrame([[texto, etiqueta, datetime.now()]], columns=['clean_text', 'y', 'fecha_recoleccion'])
    header = not os.path.exists(DATASET_FEEDBACK)
    nuevo_dato.to_csv(DATASET_FEEDBACK, mode='a', header=header, index=False)

    return dict_grafico, "### ✨ Análisis completado y guardado."
