from fastapi.testclient import TestClient
from src.api import app

# Creamos un cliente de pruebas que levanta la API de forma virtual
client = TestClient(app)

def test_comentario_seguro():
    """Prueba que el modelo clasifica correctamente un texto positivo/neutral"""
    response = client.post("/analyze", json={"text": "¡Me ha encantado este vídeo, gran trabajo!"})
    
    # Comprobamos que la API responde bien (200 OK)
    assert response.status_code == 200
    
    # Comprobamos la lógica del modelo
    datos = response.json()
    assert datos["es_toxico"] is False
    assert "score_confianza" in datos
    assert "etiqueta_modelo" in datos

def test_comentario_toxico():
    """Prueba que el modelo detecta un texto ofensivo"""
    response = client.post("/analyze", json={"text": "Eres un idiota y tu contenido es basura"})
    
    assert response.status_code == 200
    datos = response.json()
    
    # Aquí verificamos que el modelo realmente bloquea lo malo
    assert datos["es_toxico"] is True

def test_error_formato_incorrecto():
    """Prueba que la API maneja bien si le enviamos datos mal formateados"""
    # Enviamos un JSON sin el campo 'text' que espera la API
    response = client.post("/analyze", json={"comentario": "Esto debería fallar"})
    
    # FastAPI debería rechazarlo con un 422 Unprocessable Entity automáticamente
    assert response.status_code == 422