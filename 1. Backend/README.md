# Backend

Esta carpeta contiene el backend de la aplicación, desarrollado con FastAPI. Su función principal es procesar las peticiones recibidas desde el frontend, analizar los ingredientes cosméticos y devolver los resultados obtenidos por el sistema.

## Configuración previa

Por motivos de seguridad, el archivo `.env` real no se incluye en el repositorio, ya que contiene credenciales privadas.

En su lugar, se proporciona un archivo `.env.example` con la estructura necesaria. Para ejecutar el backend, debe copiarse o renombrarse como `.env` y completarse con una API Key válida:

```bash
cp .env.example .env
```

El archivo `.env` debe incluir, al menos, el modelo utilizado y la clave de API de GeminiApi correspondiente. En caso de que el corrector necesite una credencial temporal para probar la aplicación y no pueda generarla por su cuenta, puede solicitármela por correo.

El archivo `.env` no debe subirse al repositorio.

## Ejecución del backend

Para que la aplicación funcione correctamente deben estar activos dos procesos:

1. El servidor FastAPI.
2. El túnel público con ngrok, que permite exponer el backend a través de internet.

### 1. Levantar FastAPI

Desde esta carpeta, ejecutar:

```bash
python -m uvicorn backend_api:app --host 0.0.0.0 --port 8000 --reload
```

El backend quedará disponible localmente en el puerto `8000`.

### 2. Exponer el backend con ngrok

En otra terminal, ejecutar:

```bash
ngrok http --url=altitude-vintage-grudging.ngrok-free.dev 8000
```

Este comando permite que el frontend pueda conectarse al backend mediante una URL pública, incluso si no se encuentra en la misma red local.

Ambos procesos deben permanecer activos mientras se utilice la aplicación.

## Contenido principal

La carpeta incluye los ficheros principales del backend, entre ellos:

* `backend_api.py`: punto de entrada principal de la API.
* `ingredient_engine.py`: lógica de análisis de ingredientes.
* `ocr_engine.py`: procesamiento OCR.
* `image_preprocessor.py`: preprocesado de imágenes.
* `analysis_pipeline.py`: flujo general de análisis.
* `ai_scorer.py`: apoyo a la valoración de resultados.
* `product_cache_db.py`: gestión de caché de productos.
* `data/`: datos auxiliares utilizados por el backend.
* `.env.example`: plantilla de configuración del entorno.

## Notas

El frontend debe estar configurado para llamar a la URL pública generada mediante ngrok. Si se cambia la URL de ngrok, será necesario actualizar también la configuración correspondiente en el frontend.
