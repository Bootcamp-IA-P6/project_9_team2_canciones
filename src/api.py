import os
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline
import torch
from dotenv import load_dotenv

# 1. Cargar las variables del archivo .env
load_dotenv()

# 2. Obtener el token de forma segura
# (Cambia "HF_TOKEN" por el nombre exacto que le hayas puesto a tu variable en el .env)
huggingface_token = os.getenv("HF_TOKEN")

if not huggingface_token:
    print("⚠️ CUIDADO: No se ha encontrado el token en el archivo .env")

app = FastAPI()

# 3. Detectar hardware para aceleración (Metal Performance Shaders)
device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Hardware seleccionado para inferencia: {device.upper()}")

# 4. Cargar el modelo PASÁNDOLE EL TOKEN
MODEL_NAME = "ToxicFilterAI/distilbert-toxicidad"
print(f"Cargando modelo {MODEL_NAME} en memoria...")

# ¡AQUÍ ESTÁ LA MAGIA! Le pasamos token=huggingface_token
classifier = pipeline(
    "text-classification", 
    modelo=MODEL_NAME, 
    device=device, 
    token=huggingface_token
)

# 5. Estructura de entrada
class CommentRequest(BaseModel):
    text: str

# 6. Endpoint de análisis
@app.post("/analyze")
def analyze_comment(req: CommentRequest):
    result = classifier(req.text)[0]
    label = result['label']
    score = result['score']
    
    es_toxico = True if label == "NEGATIVE" else False

    return {
        "es_toxico": es_toxico,
        "score_confianza": score,
        "etiqueta_modelo": label
    }