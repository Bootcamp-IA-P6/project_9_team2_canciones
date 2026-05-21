# 1. Usar una imagen oficial de Python ligera
FROM python:3.11-slim

# 2. Configurar variables de entorno para que Python sea más rápido
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# 3. Establecer el directorio de trabajo
WORKDIR /app

# 4. Instalar UV
RUN pip install uv

# 5. Copiar los archivos de configuración
COPY pyproject.toml uv.lock ./

# 6. Sincronizar las dependencias (uv creará un .venv dentro de /app)
# El flag --frozen asegura que se instalen exactamente las versiones del uv.lock
RUN uv sync --frozen

# 7. Copiar el código fuente
COPY src/ ./src/

# 8. Añadir el entorno virtual al PATH del contenedor
ENV PATH="/app/.venv/bin:$PATH"

# 9. Exponer el puerto
EXPOSE 8000

# 10. Comando para arrancar la aplicación
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]