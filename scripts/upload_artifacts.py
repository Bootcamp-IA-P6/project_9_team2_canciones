import os
from dotenv import load_dotenv
from huggingface_hub import HfApi, login


# Busca el archivo .env en la raíz y lo carga
load_dotenv()

# Extrae el token de forma segura
HF_TOKEN = os.getenv("HF_TOKEN")

if not HF_TOKEN:
    raise ValueError("❌ ERROR: No se ha encontrado la variable HF_TOKEN en el archivo .env")

login(token=HF_TOKEN)


# 2. CONFIGURACIÓN DE RUTAS DINÁMICAS

DIRECTORIO_ACTUAL = os.path.dirname(os.path.abspath(__file__)) 
RAIZ_PROYECTO = os.path.dirname(DIRECTORIO_ACTUAL)             
ruta_distilbert = os.path.join(RAIZ_PROYECTO, "models", "distilbert")

api = HfApi()
REPO_IDENTIFIER = "ToxicFilterAI/distilbert-toxicidad" 

print("🚀 Iniciando la transferencia de artefactos hacia Hugging Face...")

# ==========================================
# 3. SUBIDA DE ARTEFACTOS
# ==========================================
print(f"📤 Subiendo modelo desde: {ruta_distilbert}")
api.upload_folder(
    folder_path=ruta_distilbert,
    repo_id=REPO_IDENTIFIER,
    repo_type="model",
)

print("\n✅ ¡Proceso completado exitosamente y de forma segura!")