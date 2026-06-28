import os
import pickle
import numpy as np
import warnings

# Silenciar las advertencias de des-serialización de modelos de scikit-learn de versiones distintas
warnings.filterwarnings("ignore", category=UserWarning, message="Trying to unpickle estimator")
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

app = FastAPI(title="Motor de Inferencia - Admisión USACH")

# Configuración de rutas estáticas y plantillas HTML
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

import json

# Carga de Modelos apuntando a la carpeta /models
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

try:
    with open(os.path.join(MODEL_DIR, "modelo_logistico.pkl"), "rb") as f:
        modelo_logistico = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "modelo_kmeans.pkl"), "rb") as f:
        modelo_kmeans = pickle.load(f)
except Exception as e:
    print(f"Error crítico al cargar los modelos .pkl: {e}")

# Carga de ponderaciones de carreras
CAREER_WEIGHTS_FILE = os.path.join(BASE_DIR, "careers_weights.json")
try:
    with open(CAREER_WEIGHTS_FILE, "r", encoding="utf-8") as f:
        careers_weights = json.load(f)
except Exception as e:
    print(f"Error crítico al cargar careers_weights.json: {e}")
    careers_weights = {}

DICT_CORTES = {
  "ADMINISTRACIÓN PÚBLICA": 736.7,
  "ANÁLISIS Y GESTIÓN DE PROCESOS PRODUCTIVOS": 506.45,
  "ANALISTA EN COMPUTACIÓN CIENTÍFICA": 674.1,
  "ARQUITECTURA": 727.1,
  "ASTROFÍSICA CON MENCIÓN EN CIENCIA DE DATOS": 723.6,
  "BACHILLERATO EN CIENCIAS Y HUMANIDADES": 767.8,
  "BIOQUÍMICA": 812.75,
  "CONTADOR PÚBLICO Y AUDITOR (DIURNO)": 707.75,
  "DERECHO": 775.3,
  "DISEÑO EN COMUNICACIÓN VISUAL": 686.2,
  "DISEÑO INDUSTRIAL": 664.1,
  "ENFERMERÍA": 810.75,
  "GESTIÓN DE PERSONAS": 636.6,
  "INGENIERÍA CIVIL BIOMÉDICA": 747.9,
  "INGENIERÍA CIVIL EN AMBIENTE": 653.6,
  "INGENIERÍA CIVIL EN BIOTECNOLOGÍA": 741.1,
  "INGENIERÍA CIVIL EN ELECTRICIDAD": 762.6,
  "INGENIERÍA CIVIL EN GEOMENSURA Y GEOMÁTICA": 678.45,
  "INGENIERÍA CIVIL INDUSTRIAL": 805.9,
  "INGENIERÍA CIVIL EN MECÁNICA": 755.15,
  "INGENIERÍA CIVIL EN METALURGIA": 743.2,
  "INGENIERÍA CIVIL EN MINAS": 784.45,
  "INGENIERÍA CIVIL EN OBRAS CIVILES": 732.45,
  "INGENIERÍA CIVIL EN QUÍMICA": 745.15,
  "INGENIERÍA CIVIL EN TELEMÁTICA": 689.8,
  "INGENIERÍA CIVIL EN TERRITORIO Y MEDIOAMBIENTE": 604.35,
  "INGENIERÍA CIVIL MECATRÓNICA": 728.95,
  "INGENIERÍA COMERCIAL": 741.75,
  "INGENIERÍA DE ALIMENTOS": 561.1,
  "INGENIERÍA DE EJECUCIÓN EN CLIMATIZACIÓN": 593.9,
  "INGENIERÍA DE EJECUCIÓN EN COMPUTACIÓN E INFORMÁTICA": 750.25,
  "INGENIERÍA DE EJECUCIÓN EN ELECTRICIDAD": 727.0,
  "INGENIERÍA DE EJECUCIÓN INDUSTRIAL": 728.55,
  "INGENIERÍA DE EJECUCIÓN EN MECÁNICA": 701.4,
  "INGENIERÍA DE EJECUCIÓN EN METALURGIA": 697.0,
  "INGENIERÍA DE EJECUCIÓN EN MINAS": 720.5,
  "INGENIERÍA DE EJECUCIÓN EN QUÍMICA": 634.25,
  "INGENIERÍA EN AGRONEGOCIOS": 625.1,
  "INGENIERÍA ESTADÍSTICA": 709.5,
  "INGENIERÍA FÍSICA": 668.55,
  "INGENIERÍA MATEMÁTICA": 694.5,
  "KINESIOLOGÍA": 764.3,
  "LICENCIATURA EN CIENCIAS DE LA ACTIVIDAD FÍSICA / ENTRENADOR DEPORTIVO": 662.3,
  "LICENCIATURA EN CIENCIAS DE LA ACTIVIDAD FÍSICA / TERAPEUTA EN ACTIVIDAD FÍSICA Y SALUD": 478.7,
  "LICENCIATURA EN ESTUDIOS INTERNACIONALES": 790.4,
  "LICENCIATURA EN HISTORIA": 666.1,
  "LICENCIATURA EN LINGUÍSTICA APLICADA A LA TRADUCCIÓN INGLÉS - JAPONÉS E INGLÉS PORTUGUÉS": 770.7,
  "MEDICINA": 937.8,
  "OBSTETRICIA Y PUERICULTURA": 785.85,
  "PEDAGOGÍA EN CASTELLANO": 659.6,
  "PEDAGOGÍA EN EDUCACIÓN FÍSICA": 621.6,
  "PEDAGOGÍA EN EDUCACIÓN GENERAL BÁSICA": 662.1,
  "PEDAGOGÍA EN FILOSOFÍA": 598.4,
  "PEDAGOGÍA EN FÍSICA Y MATEMÁTICA": 582.5,
  "PEDAGOGÍA EN HISTORIA Y CIENCIAS SOCIALES": 690.5,
  "PEDAGOGÍA EN INGLÉS": 702.1,
  "PEDAGOGÍA EN MATEMÁTICA Y COMPUTACIÓN": 537.6,
  "PEDAGOGÍA EN QUÍMICA Y BIOLOGÍA": 631.9,
  "PERIODISMO": 700.3,
  "PSICOLOGÍA": 810.5,
  "PUBLICIDAD": 684.3,
  "QUÍMICA": 749.9,
  "QUÍMICA Y FARMACIA": 861.45,
  "TÉCNICO UNIVERSITARIO EN ANÁLISIS QUÍMICO Y FÍSICO": 556.75,
  "TECNOLOGÍA EN ALIMENTOS": 457.5,
  "TECNOLOGÍA EN AUTOMATIZACIÓN INDUSTRIAL": 633.1,
  "TECNOLOGÍA EN CONSTRUCCIONES": 462.45,
  "TECNOLOGÍA EN MANTENIMIENTO INDUSTRIAL": 555.6,
  "TECNOLOGÍA EN TELECOMUNICACIONES": 592.5,
  "TERAPIA OCUPACIONAL": 710.5
}

DICT_CLUSTERS = {
    0: "Perfil Rezagado",         # PP~468, NEM~5.4, Rank~3.7 — bajo rendimiento, 22% admitidos
    1: "Excelencia Académica",    # PP~692, NEM~6.3, Rank~2.7 — alto rendimiento, 64% admitidos
    2: "Esfuerzo / Al Límite"     # PP~619, NEM~6.1, Rank~2.2 — ranking alto, 100% admitidos
}

# Parámetros de escalamiento (StandardScaler) — modelo reentrenado con SMOTENC
PUNTAJE_PONDERADO_MEAN, PUNTAJE_PONDERADO_STD = 544.831503, 107.672719
NEM_MEAN, NEM_STD = 5.721250, 0.510852
RANK_MEAN, RANK_STD = 3.148050, 0.982636
CORTE_MEAN, CORTE_STD = 516.128614, 75.212943
BRECHA_MEAN, BRECHA_STD = 28.702889, 82.83

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    # Renderiza el archivo index.html pasando los pesajes de las carreras
    return templates.TemplateResponse(request, "index.html", {
        "request": request,
        "careers_weights": careers_weights
    })

@app.post("/predict")
async def predict(
    carrera: str = Form(...),
    nem: float = Form(...),
    rank: int = Form(...),
    paes_lectora: float = Form(...),
    paes_m1: float = Form(...),
    paes_m2: float = Form(...),
    paes_ciencias: float = Form(...),
    paes_historia: float = Form(...)
):
    # 1. Obtener puntaje de corte de la carrera seleccionada
    puntaje_corte = DICT_CORTES.get(carrera, CORTE_MEAN)
    
    # 2. Calcular puntaje ponderado real
    # Convertir NEM (escala 4.0 - 7.0) a puntaje PAES equivalente (escala 150 - 1000)
    nem_score = 150.0 + (nem - 4.0) * (1000.0 - 150.0) / 3.0
    
    # Convertir Rank (1 a 4) a puntaje PAES equivalente (escala 150 - 1000)
    # Rank 1 es el mejor rendimiento escolar (1000 ptos) y Rank 4 es el menor (150 ptos)
    rank_score = 1000.0 - (rank - 1) * (1000.0 - 150.0) / 3.0
    
    weights = careers_weights.get(carrera)
    if weights:
        w_nem = weights.get("nem", 0)
        w_rank = weights.get("rank", 0)
        w_lectora = weights.get("lectora", 0)
        w_m1 = weights.get("m1", 0)
        w_m2 = weights.get("m2", 0)
        w_hist = weights.get("historia", 0)
        w_cie = weights.get("ciencias", 0)
        
        # Lógica de selectiva Ciencias o Historia: si la carrera acepta ambas en un pool y
        # el porcentaje total sumado con ambas superaría el 100%, elegimos el puntaje máximo
        if w_hist > 0 and w_cie > 0 and (w_nem + w_rank + w_lectora + w_m1 + w_m2 + w_hist + w_cie > 100):
            best_elective = max(paes_historia, paes_ciencias)
            puntaje_ponderado = (
                (nem_score * w_nem) +
                (rank_score * w_rank) +
                (paes_lectora * w_lectora) +
                (paes_m1 * w_m1) +
                (paes_m2 * w_m2) +
                (best_elective * w_hist)
            ) / 100.0
        else:
            puntaje_ponderado = (
                (nem_score * w_nem) +
                (rank_score * w_rank) +
                (paes_lectora * w_lectora) +
                (paes_m1 * w_m1) +
                (paes_m2 * w_m2) +
                (paes_historia * w_hist) +
                (paes_ciencias * w_cie)
            ) / 100.0
    else:
        # Fallback a ponderación estándar 40% M1, 30% NEM, 30% Rank
        puntaje_ponderado = (paes_m1 * 0.4) + (nem_score * 0.3) + (rank_score * 0.3)
    
    # 3. Escalar las variables de entrada de acuerdo a StandardScaler del entrenamiento
    ponderado_scaled = (puntaje_ponderado - PUNTAJE_PONDERADO_MEAN) / PUNTAJE_PONDERADO_STD
    nem_scaled = (nem - NEM_MEAN) / NEM_STD
    rank_scaled = (rank - RANK_MEAN) / RANK_STD
    corte_scaled = (puntaje_corte - CORTE_MEAN) / CORTE_STD
    
    brecha_puntaje = puntaje_ponderado - puntaje_corte
    brecha_scaled = (brecha_puntaje - BRECHA_MEAN) / BRECHA_STD
    
    # 4. Vectorización
    # K-Means espera 4 features
    input_kmeans = np.array([[ponderado_scaled, nem_scaled, rank_scaled, corte_scaled]])
    # Regresión Logística espera 5 features (incluye brecha)
    input_logistico = np.array([[ponderado_scaled, nem_scaled, rank_scaled, corte_scaled, brecha_scaled]])
    
    # 5. Inferencia con los modelos cargados
    pred_cluster = int(modelo_kmeans.predict(input_kmeans)[0])
    pred_admit = int(modelo_logistico.predict(input_logistico)[0])
    
    # 6. Decisión de admisión
    admitido_real = puntaje_ponderado >= puntaje_corte

    # ── Capa de corrección determinista (DESACTIVADA para prueba del modelo puro) ──
    # Descomentar para reactivar la guardia de seguridad:
    # MARGEN_OVERRIDE = 20.0
    # override_aplicado = False
    # if pred_admit == 1 and puntaje_ponderado < puntaje_corte - MARGEN_OVERRIDE:
    #     pred_admit = 0
    #     override_aplicado = True
    # elif pred_admit == 0 and puntaje_ponderado > puntaje_corte + MARGEN_OVERRIDE:
    #     pred_admit = 1
    #     override_aplicado = True
    override_aplicado = False  # sin override activo

    admitido = "SÍ" if pred_admit == 1 else "NO"

    # Advertencia cuando hay discrepancia residual (dentro del margen de ±20 pts)
    advertencia_modelo = bool(pred_admit != int(admitido_real))
    
    # Regla de negocio: alerta si el alumno tiene buen NEM pero fue rechazado
    # Cluster 0 = Rezagados (buen candidato para alerta si tiene NEM alto)
    alerta_fuga = bool(pred_cluster == 0 and pred_admit == 0 and nem >= 6.2)
        
    return JSONResponse(content={
        "carrera": carrera,
        "cluster_id": pred_cluster,
        "perfil": DICT_CLUSTERS.get(pred_cluster, "Desconocido"),
        "admitido": admitido,
        "admitido_modelo": "SÍ" if pred_admit == 1 else "NO",
        "admitido_real": "SÍ" if admitido_real else "NO",
        "advertencia_modelo": advertencia_modelo,
        "override_aplicado": override_aplicado,
        "alerta_fuga": alerta_fuga,
        "puntaje_ponderado": round(puntaje_ponderado, 2),
        "puntaje_corte": puntaje_corte
    })