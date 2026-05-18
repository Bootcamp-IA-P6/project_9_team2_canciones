import os
from huggingface_hub import snapshot_download

# =====================================================================
# 1. CONFIGURACIÓN DE RUTAS DINÁMICAS (Estructura real del proyecto)
# =====================================================================
# Detecta la carpeta 'scripts/' donde vive este archivo
DIRECTORIO_ACTUAL = os.path.dirname(os.path.abspath(__file__)) 

# Sube un nivel para situarse en la raíz del proyecto
RAIZ_PROYECTO = os.path.dirname(DIRECTORIO_ACTUAL)             

# Define el destino exacto: la carpeta 'models/distilbert/' en la raíz
ruta_destino = os.path.join(RAIZ_PROYECTO, "models", "distilbert")

# Identificador oficial del repositorio de la organización
REPO_IDENTIFIER = "ToxicFilterAI/distilbert-toxicidad"

# =====================================================================
# 2. DESCARGA AUTOMATIZADA DESDE HUGGING FACE
# =====================================================================
print("📥 Iniciando la descarga del modelo oficial de ToxicFilterAI...")
print(f"📦 Repositorio origen: huggingface.co/{REPO_IDENTIFIER}")
print(f"📂 Destino local: {ruta_destino}")
print("⏳ Esto puede tardar un poco dependiendo de tu conexión (aprox. 268 MB)...\n")

try:
    # snapshot_download se encarga de crear las carpetas si no existen
    snapshot_download(
        repo_id=REPO_IDENTIFIER,
        local_dir=ruta_destino,
        local_dir_use_symlinks=False  # Evita problemas de permisos de administrador en Windows
    )
    print("\n✅ ¡Modelo y tokenizador descargados con éxito!")
    print("🚀 Tu entorno local está perfectamente sincronizado y listo para el backend.")

except Exception as e:
    print(f"\n❌ ERROR CRÍTICO durante la descarga: {e}")
    print(" Asegúrate de tener conexión a internet y de haber ejecutado: pip install huggingface_hub")