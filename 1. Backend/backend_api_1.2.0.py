"""
backend_api.py
---------------
API FastAPI para el backend del TFG con flujo de revisión humana:

    imagen/texto -> OCR -> resolución de ingredientes -> decisión:
        - completed: se puede llamar a Gemini directamente.
        - needs_review: se devuelve al frontend la imagen resaltada + opciones dudosas.

Endpoints principales:
    GET  /health
    POST /analyze               multipart/form-data con imagen o texto
    POST /analyze-base64        JSON con imagen en base64 o texto
    POST /confirm-ingredient    confirma una sola duda y devuelve la siguiente
    POST /confirm-ingredients   compatibilidad: confirma varias decisiones en lote
    POST /score                 puntúa un ai_input ya generado

Uso local:
    pip install fastapi uvicorn python-multipart pydantic
    python -m uvicorn backend_api:app --host 0.0.0.0 --port 8000 --reload

Requisitos en la misma carpeta:
    - analysis_pipeline.py con run_analysis(...), apply_review_decision(...) y apply_review_decisions(...)
    - ai_scorer.py con score_from_ai_input(...)
    - ingredient_engine.py
    - ocr_engine.py
    - ingredient_catalogue.json
    - ai_ingredient_catalogue.jsonl
    - .env con GEMINI_API_KEY si se usa scoring real
"""

from __future__ import annotations

import base64
import copy
import mimetypes
import os
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

DEFAULT_CATALOGUE_PATH = BASE_DIR / "ingredient_catalogue.json"
DEFAULT_AI_CATALOGUE_PATH = BASE_DIR / "ai_ingredient_catalogue.jsonl"
DEFAULT_REVIEW_OUTPUT_DIR = BASE_DIR / "review_outputs"

DEFAULT_LANG = "eng"
DEFAULT_MAX_INGREDIENTS = 80
DEFAULT_MAX_INPUT_CHARS = 120_000

# Caché temporal para análisis que esperan confirmación del usuario.
# Para el TFG/prototipo local es suficiente. En producción se cambiaría por Redis/BD.
PENDING_ANALYSES: Dict[str, Dict[str, Any]] = {}
PENDING_TTL_SECONDS = int(os.getenv("PENDING_ANALYSIS_TTL_SECONDS", "3600"))
MAX_PENDING_ANALYSES = int(os.getenv("MAX_PENDING_ANALYSES", "100"))


app = FastAPI(
    title="Cosmetic Analyzer Backend - TFG",
    version="1.2.0",
    description="Backend local para OCR, revisión incremental de ingredientes dudosos y scoring cosmético con IA.",
)

# Para desarrollo local: app móvil/web en otro puerto o dispositivo de la misma red.
# En producción se debería limitar allow_origins a los dominios/IP concretos.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeBase64Request(BaseModel):
    image_base64: Optional[str] = Field(default=None, description="Imagen en base64. Puede venir con o sin prefijo data:image/...")
    text: Optional[str] = Field(default=None, description="Texto OCR/lista de ingredientes ya extraída. Si se pasa, tiene prioridad sobre la imagen.")
    filename: str = Field(default="uploaded_image.jpg")
    psm: Optional[int] = Field(default=None, description="PSM de Tesseract. Recomendado: 6 para recorte, 11 para imagen completa.")
    lang: str = Field(default=DEFAULT_LANG)
    score: bool = Field(default=False, description="Si true, llama a Gemini solo cuando no haya dudas.")
    mock: bool = Field(default=False, description="Si true, no llama a Gemini; usa scoring local de prueba.")
    model: Optional[str] = Field(default=None, description="Modelo Gemini opcional, por ejemplo gemini-2.5-flash")
    max_ingredients: int = Field(default=DEFAULT_MAX_INGREDIENTS)
    max_input_chars: int = Field(default=DEFAULT_MAX_INPUT_CHARS)
    include_debug_context: bool = Field(default=False)
    include_review_image_base64: bool = Field(default=True, description="Si true, incrusta la imagen resaltada en review.highlight_image_base64.")


class ReviewDecision(BaseModel):
    review_id: int = Field(description="ID de la duda devuelta en review.next_review_item.review_id o review.items[].review_id")
    action: Optional[str] = Field(
        default=None,
        description=(
            "accept para aceptar la propuesta principal; "
            "reject_manual_candidate para responder No a una confirmación manual; "
            "not_found para marcar que no está en catálogo."
        ),
    )
    source: Optional[str] = Field(default=None, description="Opcional: selected_option/manual/etc.")
    canonical_inci: Optional[str] = Field(default=None, description="INCI elegido desde una opción ya devuelta por el backend.")
    selected_canonical_inci: Optional[str] = Field(default=None, description="Alias recomendado para canonical_inci cuando se elige una opción.")
    manual_text: Optional[str] = Field(default=None, description="Texto escrito manualmente por el usuario. Este sí vuelve a pasar por fuzzy.")
    manual_inci: Optional[str] = Field(default=None, description="Alias para manual_text.")
    value: Optional[str] = Field(default=None, description="Campo flexible: se interpreta según source/action.")
    text: Optional[str] = Field(default=None, description="Campo flexible: se interpreta según source/action.")

    class Config:
        extra = "allow"


class ConfirmIngredientRequest(BaseModel):
    analysis_id: str = Field(description="analysis_id devuelto por /analyze o por la última llamada incremental")
    decision: ReviewDecision = Field(description="Una única decisión del usuario para la duda actual.")
    score: bool = Field(default=True, description="Si true, llama a Gemini cuando ya no queden dudas.")
    mock: bool = Field(default=False, description="Si true, no llama a Gemini; usa scoring local de prueba.")
    model: Optional[str] = Field(default=None)
    max_ingredients: int = DEFAULT_MAX_INGREDIENTS
    max_input_chars: int = DEFAULT_MAX_INPUT_CHARS
    include_debug_context: bool = Field(default=False)
    include_review_image_base64: bool = Field(default=True)
    pending_analysis: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Opcional: análisis pendiente completo si no se quiere usar la caché por analysis_id.",
    )


class ConfirmIngredientsRequest(BaseModel):
    analysis_id: str = Field(description="analysis_id devuelto por /analyze cuando status=needs_review")
    decisions: List[ReviewDecision] = Field(description="Decisiones en lote. Para frontend incremental usa /confirm-ingredient.")
    score: bool = Field(default=True, description="Si true, llama a Gemini cuando ya no queden dudas.")
    mock: bool = Field(default=False, description="Si true, no llama a Gemini; usa scoring local de prueba.")
    model: Optional[str] = Field(default=None)
    max_ingredients: int = DEFAULT_MAX_INGREDIENTS
    max_input_chars: int = DEFAULT_MAX_INPUT_CHARS
    include_debug_context: bool = Field(default=False)
    include_review_image_base64: bool = Field(default=True)
    pending_analysis: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Opcional: análisis pendiente completo si no se quiere usar la caché por analysis_id.",
    )


class ScoreRequest(BaseModel):
    data: Dict[str, Any] = Field(description="Puede ser ai_input_compact.json o analysis_pipeline_result.json completo")
    mock: bool = False
    model: Optional[str] = None
    max_ingredients: int = DEFAULT_MAX_INGREDIENTS
    max_input_chars: int = DEFAULT_MAX_INPUT_CHARS


class ApiError(RuntimeError):
    """Error controlado de la API."""


class NotFoundApiError(ApiError):
    """Recurso no encontrado."""


def _model_to_dict(model: Any) -> Dict[str, Any]:
    """Compatibilidad Pydantic v1/v2."""
    if hasattr(model, "model_dump"):
        return model.model_dump(exclude_none=True)
    if hasattr(model, "dict"):
        return model.dict(exclude_none=True)
    if isinstance(model, dict):
        return {k: v for k, v in model.items() if v is not None}
    return {}


def _check_backend_files() -> Dict[str, bool]:
    """Comprueba que los ficheros clave existen en la carpeta del backend."""
    files = {
        "analysis_pipeline.py": BASE_DIR / "analysis_pipeline.py",
        "ai_scorer.py": BASE_DIR / "ai_scorer.py",
        "ingredient_engine.py": BASE_DIR / "ingredient_engine.py",
        "ocr_engine.py": BASE_DIR / "ocr_engine.py",
        "ingredient_catalogue.json": DEFAULT_CATALOGUE_PATH,
        "ai_ingredient_catalogue.jsonl": DEFAULT_AI_CATALOGUE_PATH,
    }
    return {name: path.exists() for name, path in files.items()}


def _missing_required_files() -> List[str]:
    status = _check_backend_files()
    return [name for name, exists in status.items() if not exists]


def _guess_suffix(filename: str) -> str:
    suffix = Path(filename or "").suffix.lower()
    if suffix in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}:
        return suffix
    return ".jpg"


def _strip_data_url_prefix(image_base64: str) -> str:
    value = image_base64.strip()
    if "," in value and value.lower().startswith("data:image"):
        return value.split(",", 1)[1]
    return value


def _clean_optional_text(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None

    value = value.strip()
    if not value:
        return None

    if value.lower() in {"string", "null", "none", "undefined"}:
        return None

    return value


def _write_temp_image_bytes(image_bytes: bytes, *, suffix: str) -> Path:
    temp_dir = Path(tempfile.gettempdir()) / "cosmetic_tfg_uploads"
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_path = temp_dir / f"{uuid.uuid4().hex}{suffix}"
    temp_path.write_bytes(image_bytes)
    return temp_path


def _image_file_to_data_url(path_value: Optional[str]) -> Optional[str]:
    if not path_value:
        return None

    path = Path(path_value)
    if not path.exists() or not path.is_file():
        return None

    mime_type, _ = mimetypes.guess_type(path.name)
    if not mime_type:
        mime_type = "image/png"

    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def _attach_review_image_base64(analysis_result: Dict[str, Any], *, include: bool = True) -> Dict[str, Any]:
    """Añade review.highlight_image_base64 sin modificar el análisis guardado en caché."""
    public = copy.deepcopy(analysis_result)
    if not include:
        return public

    review = public.get("review")
    if not isinstance(review, dict):
        return public

    image_path = review.get("highlight_image_path")
    if not image_path and isinstance(review.get("highlight"), dict):
        image_path = review["highlight"].get("image_path")

    data_url = _image_file_to_data_url(image_path)
    if data_url:
        review["highlight_image_base64"] = data_url

    return public


def _cleanup_pending() -> None:
    now = time.time()
    expired = [analysis_id for analysis_id, item in PENDING_ANALYSES.items() if float(item.get("expires_at", 0)) <= now]
    for analysis_id in expired:
        PENDING_ANALYSES.pop(analysis_id, None)

    if len(PENDING_ANALYSES) <= MAX_PENDING_ANALYSES:
        return

    ordered = sorted(PENDING_ANALYSES.items(), key=lambda pair: float(pair[1].get("created_ts", 0)))
    for analysis_id, _ in ordered[: max(0, len(PENDING_ANALYSES) - MAX_PENDING_ANALYSES)]:
        PENDING_ANALYSES.pop(analysis_id, None)


def _store_pending_analysis(analysis_result: Dict[str, Any]) -> Tuple[str, float]:
    _cleanup_pending()
    analysis_id = str(analysis_result.get("analysis_id") or uuid.uuid4().hex)
    analysis_result["analysis_id"] = analysis_id
    now = time.time()
    expires_at = now + PENDING_TTL_SECONDS
    PENDING_ANALYSES[analysis_id] = {
        "created_ts": now,
        "expires_at": expires_at,
        "analysis": copy.deepcopy(analysis_result),
    }
    return analysis_id, expires_at


def _get_pending_analysis(analysis_id: str) -> Dict[str, Any]:
    _cleanup_pending()
    record = PENDING_ANALYSES.get(analysis_id)
    if not record:
        raise NotFoundApiError(
            "No encuentro ese analysis_id pendiente. Puede haber caducado, haberse confirmado ya, "
            "o haberse reiniciado el backend. Repite /analyze o envía pending_analysis en el body."
        )
    return copy.deepcopy(record["analysis"])


def _delete_pending_analysis(analysis_id: str) -> None:
    PENDING_ANALYSES.pop(analysis_id, None)


def _load_analysis_pipeline():
    try:
        from analysis_pipeline import apply_review_decision, apply_review_decisions, run_analysis  # type: ignore
    except Exception as exc:
        raise ApiError(
            "No puedo importar run_analysis/apply_review_decision/apply_review_decisions desde analysis_pipeline.py. "
            "Comprueba que el archivo nuevo está en la misma carpeta y no tiene errores de sintaxis."
        ) from exc
    return run_analysis, apply_review_decision, apply_review_decisions


def _load_ai_scorer():
    try:
        from ai_scorer import extract_ai_input, score_from_ai_input  # type: ignore
    except Exception as exc:
        raise ApiError(
            "No puedo importar score_from_ai_input desde ai_scorer.py. "
            "Comprueba que el archivo está en la misma carpeta y que es la versión nueva de Gemini."
        ) from exc
    return extract_ai_input, score_from_ai_input


def _run_analysis_internal(
    *,
    image_path: Optional[Path] = None,
    text: Optional[str] = None,
    psm: Optional[int] = None,
    lang: str = DEFAULT_LANG,
    include_debug_context: bool = False,
) -> Dict[str, Any]:
    if not text and not image_path:
        raise ApiError("Debes enviar una imagen o un texto.")

    if not DEFAULT_CATALOGUE_PATH.exists():
        raise ApiError(f"No existe ingredient_catalogue.json en {DEFAULT_CATALOGUE_PATH}")
    if not DEFAULT_AI_CATALOGUE_PATH.exists():
        raise ApiError(f"No existe ai_ingredient_catalogue.jsonl en {DEFAULT_AI_CATALOGUE_PATH}")

    run_analysis, _, _ = _load_analysis_pipeline()
    return run_analysis(
        image_path=image_path,
        text=text,
        catalogue_path=DEFAULT_CATALOGUE_PATH,
        ai_catalogue_path=DEFAULT_AI_CATALOGUE_PATH,
        lang=lang or DEFAULT_LANG,
        psm=psm,
        include_context=include_debug_context,
        include_ocr_attempts=False,
        debug=False,
        review_image_output_path=None,
        build_tentative_ai_input=True,
    )


def _apply_review_decision_internal(
    *,
    pending_analysis: Dict[str, Any],
    decision: Dict[str, Any],
    include_debug_context: bool = False,
) -> Dict[str, Any]:
    _, apply_review_decision, _ = _load_analysis_pipeline()
    return apply_review_decision(
        pending_analysis=pending_analysis,
        decision=decision,
        catalogue_path=DEFAULT_CATALOGUE_PATH,
        ai_catalogue_path=DEFAULT_AI_CATALOGUE_PATH,
        include_context=include_debug_context,
    )


def _apply_review_decisions_internal(
    *,
    pending_analysis: Dict[str, Any],
    decisions: List[Dict[str, Any]],
    include_debug_context: bool = False,
) -> Dict[str, Any]:
    _, _, apply_review_decisions = _load_analysis_pipeline()
    return apply_review_decisions(
        pending_analysis=pending_analysis,
        decisions=decisions,
        catalogue_path=DEFAULT_CATALOGUE_PATH,
        ai_catalogue_path=DEFAULT_AI_CATALOGUE_PATH,
        include_context=include_debug_context,
    )


def _score_internal(
    raw_data: Dict[str, Any],
    *,
    mock: bool = False,
    model: Optional[str] = None,
    max_ingredients: int = DEFAULT_MAX_INGREDIENTS,
    max_input_chars: int = DEFAULT_MAX_INPUT_CHARS,
) -> Dict[str, Any]:
    if raw_data.get("status") == "needs_review" and not isinstance(raw_data.get("ai_input"), dict):
        raise ApiError("Este análisis todavía necesita revisión; confirma ingredientes antes de llamar a Gemini.")

    extract_ai_input, score_from_ai_input = _load_ai_scorer()
    ai_input = extract_ai_input(raw_data)

    kwargs: Dict[str, Any] = {
        "mock": mock,
        "max_ingredients": max_ingredients,
        "max_input_chars": max_input_chars,
    }
    if model:
        kwargs["model"] = model

    return score_from_ai_input(ai_input, **kwargs)


def _public_analysis_response(
    analysis_result: Dict[str, Any],
    *,
    include_review_image_base64: bool = True,
    include_debug_context: bool = False,
) -> Dict[str, Any]:
    """
    Devuelve lo útil para el frontend.

    - Si status=completed, incluye ai_input para scoring.
    - Si status=needs_review, incluye review.items + imagen resaltada en base64.
    - tentative_ai_input solo se expone con include_debug_context=True.
    """
    analysis = _attach_review_image_base64(analysis_result, include=include_review_image_base64)

    public: Dict[str, Any] = {
        "status": analysis.get("status", "completed"),
        "analysis_id": analysis.get("analysis_id"),
        "created_at": analysis.get("created_at"),
        "quality": analysis.get("quality"),
        "ocr": analysis.get("ocr"),
        "ingredient_resolution": analysis.get("ingredient_resolution"),
        "review": analysis.get("review"),
        "ai_input": analysis.get("ai_input"),
    }

    if include_debug_context:
        public["input"] = analysis.get("input")
        public["tentative_ai_input"] = analysis.get("tentative_ai_input")
        public["review_applied"] = analysis.get("review_applied")

    return {key: value for key, value in public.items() if value is not None}


def _review_from_public_analysis(public_analysis: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    review = public_analysis.get("review")
    return review if isinstance(review, dict) else None


def _next_review_item(public_analysis: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    review = _review_from_public_analysis(public_analysis)
    if not review:
        return None
    next_item = review.get("next_review_item")
    if isinstance(next_item, dict):
        return next_item
    items = review.get("items") or []
    if items and isinstance(items[0], dict):
        return items[0]
    return None


def _store_or_refresh_pending(analysis: Dict[str, Any]) -> Tuple[str, float]:
    """Guarda el análisis pendiente manteniendo analysis_id estable durante el flujo incremental."""
    return _store_pending_analysis(analysis)


def _build_confirm_response(
    confirmed: Dict[str, Any],
    *,
    original_analysis_id: str,
    score: bool,
    mock: bool,
    model: Optional[str],
    max_ingredients: int,
    max_input_chars: int,
    include_review_image_base64: bool,
    include_debug_context: bool,
) -> Dict[str, Any]:
    status = str(confirmed.get("status") or "completed")
    public_analysis = _public_analysis_response(
        confirmed,
        include_review_image_base64=include_review_image_base64,
        include_debug_context=include_debug_context,
    )
    response: Dict[str, Any] = {
        "status": status,
        "analysis_id": confirmed.get("analysis_id") or original_analysis_id,
        "analysis": public_analysis,
    }

    if status == "needs_review":
        analysis_id, expires_at = _store_or_refresh_pending(confirmed)
        response["analysis_id"] = analysis_id
        response["analysis"]["analysis_id"] = analysis_id
        response["review"] = response["analysis"].get("review")
        response["next_review_item"] = _next_review_item(response["analysis"])
        response["pending_expires_at_unix"] = expires_at
        response["message"] = "Duda aplicada. Todavía queda al menos un ingrediente pendiente; muestra next_review_item."
        if score:
            response["score"] = {
                "status": "skipped",
                "reason": "needs_review",
                "message": "No se ha llamado a Gemini porque todavía quedan ingredientes pendientes.",
            }
        return response

    _delete_pending_analysis(original_analysis_id)

    if score:
        response["score"] = _score_internal(
            confirmed.get("ai_input") or confirmed,
            mock=mock,
            model=model,
            max_ingredients=max_ingredients,
            max_input_chars=max_input_chars,
        )

    return response


def _build_analyze_response(
    analysis: Dict[str, Any],
    *,
    score: bool,
    mock: bool,
    model: Optional[str],
    max_ingredients: int,
    max_input_chars: int,
    include_review_image_base64: bool,
    include_debug_context: bool,
) -> Dict[str, Any]:
    status = str(analysis.get("status") or "completed")
    response: Dict[str, Any] = {
        "status": status,
        "analysis_id": analysis.get("analysis_id"),
        "analysis": _public_analysis_response(
            analysis,
            include_review_image_base64=include_review_image_base64,
            include_debug_context=include_debug_context,
        ),
    }

    if status == "needs_review":
        analysis_id, expires_at = _store_or_refresh_pending(analysis)
        response["analysis_id"] = analysis_id
        response["analysis"]["analysis_id"] = analysis_id
        response["review"] = response["analysis"].get("review")
        response["next_review_item"] = _next_review_item(response["analysis"])
        response["pending_expires_at_unix"] = expires_at
        response["message"] = "Hay ingredientes dudosos. Resuélvelos uno a uno con /confirm-ingredient antes de puntuar con Gemini."
        if score:
            response["score"] = {
                "status": "skipped",
                "reason": "needs_review",
                "message": "No se ha llamado a Gemini porque hay ingredientes pendientes de confirmación.",
            }
        return response

    if score:
        response["score"] = _score_internal(
            analysis.get("ai_input") or analysis,
            mock=mock,
            model=model,
            max_ingredients=max_ingredients,
            max_input_chars=max_input_chars,
        )

    return response


@app.get("/")
def root() -> Dict[str, Any]:
    return {
        "status": "ok",
        "message": "Backend TFG funcionando. Abre /docs para probar la API.",
        "endpoints": [
            "/health",
            "/analyze",
            "/analyze-base64",
            "/confirm-ingredient",
            "/confirm-ingredients",
            "/score",
        ],
        "flow": {
            "completed": "Si no hay dudas, /analyze puede devolver score directamente.",
            "needs_review": "Si hay dudas, /analyze devuelve review + imagen resaltada y luego se usa /confirm-ingredient duda por duda.",
        },
    }


@app.get("/health")
def health() -> Dict[str, Any]:
    files = _check_backend_files()
    missing = [name for name, exists in files.items() if not exists]
    return {
        "status": "ok" if not missing else "warning",
        "version": app.version,
        "base_dir": str(BASE_DIR),
        "files": files,
        "missing": missing,
        "gemini_api_key_configured": bool(os.getenv("GEMINI_API_KEY")),
        "pending_analyses": len(PENDING_ANALYSES),
        "pending_ttl_seconds": PENDING_TTL_SECONDS,
    }


@app.post("/analyze")
async def analyze(
    image: Optional[UploadFile] = File(default=None),
    text: Optional[str] = Form(default=None),
    psm: Optional[int] = Form(default=None),
    lang: str = Form(default=DEFAULT_LANG),
    score: bool = Form(default=False),
    mock: bool = Form(default=False),
    model: Optional[str] = Form(default=None),
    max_ingredients: int = Form(default=DEFAULT_MAX_INGREDIENTS),
    max_input_chars: int = Form(default=DEFAULT_MAX_INPUT_CHARS),
    include_debug_context: bool = Form(default=False),
    include_review_image_base64: bool = Form(default=True),
) -> Dict[str, Any]:
    """
    Endpoint recomendado para frontend móvil/web.

    Enviar como multipart/form-data:
      - image: archivo de imagen recortada o completa
      - text: texto OCR/lista de ingredientes, si ya existe. Tiene prioridad sobre imagen.
      - psm: 6 para imagen recortada, 11 para imagen completa
      - score: true si se quiere llamar a Gemini cuando el análisis salga limpio
      - mock: true para probar sin gastar API

    Respuestas:
      - status=completed: analysis.ai_input está listo y puede venir score.
      - status=needs_review: review contiene los ingredientes dudosos y la imagen resaltada.
    """
    temp_path: Optional[Path] = None

    try:
        if image is not None:
            content = await image.read()
            if not content:
                raise ApiError("La imagen enviada está vacía.")
            temp_path = _write_temp_image_bytes(content, suffix=_guess_suffix(image.filename or "image.jpg"))

        clean_text = _clean_optional_text(text)

        analysis = _run_analysis_internal(
            image_path=temp_path,
            text=clean_text,
            psm=psm,
            lang=lang,
            include_debug_context=include_debug_context,
        )

        return _build_analyze_response(
            analysis,
            score=score,
            mock=mock,
            model=model,
            max_ingredients=max_ingredients,
            max_input_chars=max_input_chars,
            include_review_image_base64=include_review_image_base64,
            include_debug_context=include_debug_context,
        )

    except NotFoundApiError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ApiError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error interno: {exc}") from exc
    finally:
        if temp_path and temp_path.exists():
            try:
                temp_path.unlink()
            except Exception:
                pass


@app.post("/analyze-base64")
def analyze_base64(request: AnalyzeBase64Request) -> Dict[str, Any]:
    """
    Alternativa para apps móviles si prefieres mandar la imagen como base64.
    Multipart suele ser más eficiente, pero base64 es cómodo para prototipos.
    """
    temp_path: Optional[Path] = None

    try:
        if request.image_base64 and not _clean_optional_text(request.text):
            raw_base64 = _strip_data_url_prefix(request.image_base64)
            try:
                image_bytes = base64.b64decode(raw_base64, validate=False)
            except Exception as exc:
                raise ApiError("La imagen base64 no es válida.") from exc
            if not image_bytes:
                raise ApiError("La imagen base64 está vacía.")
            temp_path = _write_temp_image_bytes(image_bytes, suffix=_guess_suffix(request.filename))

        clean_text = _clean_optional_text(request.text)

        analysis = _run_analysis_internal(
            image_path=temp_path,
            text=clean_text,
            psm=request.psm,
            lang=request.lang,
            include_debug_context=request.include_debug_context,
        )

        return _build_analyze_response(
            analysis,
            score=request.score,
            mock=request.mock,
            model=request.model,
            max_ingredients=request.max_ingredients,
            max_input_chars=request.max_input_chars,
            include_review_image_base64=request.include_review_image_base64,
            include_debug_context=request.include_debug_context,
        )

    except NotFoundApiError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ApiError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error interno: {exc}") from exc
    finally:
        if temp_path and temp_path.exists():
            try:
                temp_path.unlink()
            except Exception:
                pass


@app.post("/confirm-ingredient")
def confirm_ingredient(request: ConfirmIngredientRequest) -> Dict[str, Any]:
    """
    Segunda fase incremental: resuelve una sola duda.

    Flujo recomendado del frontend:
      1. Mostrar review.next_review_item.
      2. Enviar una única decision a este endpoint.
      3. Si vuelve needs_review, mostrar el nuevo next_review_item.
      4. Si vuelve completed, ya puede venir score.
    """
    try:
        if request.pending_analysis is not None:
            pending = request.pending_analysis
        else:
            pending = _get_pending_analysis(request.analysis_id)

        decision = _model_to_dict(request.decision)
        confirmed = _apply_review_decision_internal(
            pending_analysis=pending,
            decision=decision,
            include_debug_context=request.include_debug_context,
        )

        return _build_confirm_response(
            confirmed,
            original_analysis_id=request.analysis_id,
            score=request.score,
            mock=request.mock,
            model=request.model,
            max_ingredients=request.max_ingredients,
            max_input_chars=request.max_input_chars,
            include_review_image_base64=request.include_review_image_base64,
            include_debug_context=request.include_debug_context,
        )

    except NotFoundApiError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ApiError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error interno: {exc}") from exc


@app.post("/confirm-ingredients")
def confirm_ingredients(request: ConfirmIngredientsRequest) -> Dict[str, Any]:
    """
    Compatibilidad para pruebas en Swagger: permite enviar varias decisiones en lote.

    Para el frontend real es mejor /confirm-ingredient, porque trabaja una duda cada vez.
    """
    try:
        if request.pending_analysis is not None:
            pending = request.pending_analysis
        else:
            pending = _get_pending_analysis(request.analysis_id)

        decisions = [_model_to_dict(decision) for decision in request.decisions]
        confirmed = _apply_review_decisions_internal(
            pending_analysis=pending,
            decisions=decisions,
            include_debug_context=request.include_debug_context,
        )

        return _build_confirm_response(
            confirmed,
            original_analysis_id=request.analysis_id,
            score=request.score,
            mock=request.mock,
            model=request.model,
            max_ingredients=request.max_ingredients,
            max_input_chars=request.max_input_chars,
            include_review_image_base64=request.include_review_image_base64,
            include_debug_context=request.include_debug_context,
        )

    except NotFoundApiError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ApiError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error interno: {exc}") from exc


@app.get("/pending/{analysis_id}")
def get_pending_analysis(analysis_id: str, include_review_image_base64: bool = True) -> Dict[str, Any]:
    """Permite inspeccionar un análisis pendiente por analysis_id durante desarrollo."""
    try:
        pending = _get_pending_analysis(analysis_id)
        record = PENDING_ANALYSES.get(analysis_id, {})
        public_analysis = _public_analysis_response(
            pending,
            include_review_image_base64=include_review_image_base64,
            include_debug_context=True,
        )
        return {
            "status": "ok",
            "analysis_id": analysis_id,
            "pending_expires_at_unix": record.get("expires_at"),
            "next_review_item": _next_review_item(public_analysis),
            "analysis": public_analysis,
        }
    except NotFoundApiError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ApiError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error interno: {exc}") from exc


@app.delete("/pending/{analysis_id}")
def delete_pending_analysis(analysis_id: str) -> Dict[str, Any]:
    """Borra manualmente un análisis pendiente durante desarrollo."""
    existed = analysis_id in PENDING_ANALYSES
    _delete_pending_analysis(analysis_id)
    return {"status": "deleted" if existed else "not_found", "analysis_id": analysis_id}


@app.post("/score")
def score_only(request: ScoreRequest) -> Dict[str, Any]:
    """
    Puntúa un ai_input_compact.json ya generado.
    Sirve para probar Gemini sin repetir OCR.
    """
    try:
        return _score_internal(
            request.data,
            mock=request.mock,
            model=request.model,
            max_ingredients=request.max_ingredients,
            max_input_chars=request.max_input_chars,
        )
    except ApiError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error interno: {exc}") from exc
