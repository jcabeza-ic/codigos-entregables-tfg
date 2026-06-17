"""
backend_api.py
---------------
API FastAPI para el backend del TFG con flujo de revisión humana:

    imagen/texto -> OCR -> resolución de ingredientes -> decisión:
        - completed: se puede llamar a Gemini directamente.
        - needs_review: se devuelve al frontend la imagen resaltada + opciones dudosas.

Endpoints principales:
    GET  /health
    GET  /barcode/{barcode}     busca ingredientes por código de barras en caché/Open Beauty Facts
    POST /analyze-barcode       analiza desde código de barras si hay ingredientes disponibles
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
    - product_cache_db.py para caché local SQLite y consulta a Open Beauty Facts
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
    version="1.3.0",
    description="Backend local para código de barras, OCR, revisión incremental de ingredientes dudosos y scoring cosmético con IA.",
)

# Para desarrollo local: app móvil/web en otro puerto o dispositivo de la misma red.
# En producción se debería limitar allow_origins a los dominios/IP concretos.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeBase64Request(BaseModel):
    image_base64: Optional[str] = Field(default=None, description="Imagen en base64. Puede venir con o sin prefijo data:image/...")
    text: Optional[str] = Field(default=None, description="Texto OCR/lista de ingredientes ya extraída. Si se pasa, tiene prioridad sobre la imagen.")
    barcode: Optional[str] = Field(default=None, description="Código de barras opcional. Si se informa, se guarda la lista final en la caché local al terminar.")
    product_name: Optional[str] = Field(default=None, description="Nombre de producto opcional para guardar en caché si viene de OCR.")
    brands: Optional[str] = Field(default=None, description="Marca opcional para guardar en caché si viene de OCR.")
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


class AnalyzeBarcodeRequest(BaseModel):
    barcode: str = Field(description="Código de barras del producto cosmético.")
    score: bool = Field(default=True, description="Si true, llama a Gemini cuando no haya dudas.")
    mock: bool = Field(default=False, description="Si true, no llama a Gemini; usa scoring local de prueba.")
    model: Optional[str] = Field(default=None, description="Modelo Gemini opcional, por ejemplo gemini-2.5-flash")
    max_ingredients: int = Field(default=DEFAULT_MAX_INGREDIENTS)
    max_input_chars: int = Field(default=DEFAULT_MAX_INPUT_CHARS)
    include_debug_context: bool = Field(default=False)
    include_review_image_base64: bool = Field(default=True)
    force_refresh: bool = Field(default=False, description="Si true, ignora caché local y vuelve a consultar Open Beauty Facts.")
    openbeauty_timeout: float = Field(default=8.0, ge=1.0, le=30.0, description="Timeout de la consulta externa a Open Beauty Facts.")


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
        "product_cache_db.py": BASE_DIR / "product_cache_db.py",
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




def _load_product_cache():
    try:
        from product_cache_db import (  # type: ignore
            lookup_product_by_barcode,
            needs_ocr_response,
            public_product_response,
            upsert_product,
            validate_barcode,
        )
    except Exception as exc:
        raise ApiError(
            "No puedo importar product_cache_db.py. Comprueba que está en la misma carpeta que backend_api.py."
        ) from exc
    return lookup_product_by_barcode, needs_ocr_response, public_product_response, upsert_product, validate_barcode


def _barcode_needs_ocr_payload(barcode: str, lookup_result: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    _, needs_ocr_response, public_product_response, _, validate_barcode = _load_product_cache()
    code = validate_barcode(barcode)
    message = None
    if isinstance(lookup_result, dict):
        message = lookup_result.get("message") or lookup_result.get("error")
    payload = needs_ocr_response(code, message=message)
    if isinstance(lookup_result, dict):
        payload["lookup"] = public_product_response(lookup_result)
        payload["lookup_status"] = lookup_result.get("status")
        payload["source"] = lookup_result.get("source")
    return payload


def _normalise_ingredient_list(values: Any) -> List[str]:
    if not isinstance(values, list):
        return []
    out: List[str] = []
    seen = set()
    for value in values:
        if isinstance(value, dict):
            value = value.get("canonical_inci") or value.get("raw") or value.get("name") or value.get("text")
        item = str(value or "").strip()
        if not item:
            continue
        key = item.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def _product_context_from_lookup(
    *,
    barcode: str,
    lookup_product: Optional[Dict[str, Any]] = None,
    source: Optional[str] = None,
    product_name: Optional[str] = None,
    brands: Optional[str] = None,
    image_url: Optional[str] = None,
    ingredients_text: Optional[str] = None,
    ingredients: Optional[List[str]] = None,
) -> Dict[str, Any]:
    _, _, _, _, validate_barcode = _load_product_cache()
    code = validate_barcode(barcode)
    lookup_product = lookup_product or {}
    product_block = lookup_product.get("product") if isinstance(lookup_product.get("product"), dict) else {}

    return {
        "barcode": code,
        "source": source or lookup_product.get("source") or "user_ocr",
        "product_name": product_name or lookup_product.get("product_name") or product_block.get("product_name"),
        "brands": brands or lookup_product.get("brands") or product_block.get("brands"),
        "image_url": image_url or lookup_product.get("image_url") or product_block.get("image_url"),
        "ingredients_text": ingredients_text or lookup_product.get("ingredients_text"),
        "raw_ingredients": ingredients or lookup_product.get("ingredients") or [],
    }


def _attach_product_context(
    analysis_result: Dict[str, Any],
    *,
    barcode: Optional[str] = None,
    lookup_product: Optional[Dict[str, Any]] = None,
    source: Optional[str] = None,
    product_name: Optional[str] = None,
    brands: Optional[str] = None,
    image_url: Optional[str] = None,
    ingredients_text: Optional[str] = None,
    ingredients: Optional[List[str]] = None,
) -> Dict[str, Any]:
    if not barcode:
        return analysis_result
    context = _product_context_from_lookup(
        barcode=barcode,
        lookup_product=lookup_product,
        source=source,
        product_name=product_name,
        brands=brands,
        image_url=image_url,
        ingredients_text=ingredients_text,
        ingredients=ingredients,
    )
    analysis_result = dict(analysis_result)
    analysis_result["product_context"] = context
    return analysis_result


def _public_product_context(analysis_result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    context = analysis_result.get("product_context")
    if not isinstance(context, dict) or not context.get("barcode"):
        return None
    return {
        "barcode": context.get("barcode"),
        "source": context.get("source"),
        "product": {
            "product_name": context.get("product_name"),
            "brands": context.get("brands"),
            "image_url": context.get("image_url"),
        },
        "ingredients_text": context.get("ingredients_text"),
        "raw_ingredients": context.get("raw_ingredients") or [],
    }


def _extract_raw_ingredients_for_cache(analysis_result: Dict[str, Any]) -> List[str]:
    context = analysis_result.get("product_context") if isinstance(analysis_result.get("product_context"), dict) else {}
    raw = _normalise_ingredient_list(context.get("raw_ingredients"))
    if raw:
        return raw
    parsed = ((analysis_result.get("ingredient_resolution") or {}).get("parsed_ingredients") or [])
    raw = _normalise_ingredient_list(parsed)
    if raw:
        return raw
    ai_items = ((analysis_result.get("ai_input") or {}).get("ingredients") or [])
    return _normalise_ingredient_list([item.get("raw_ocr") if isinstance(item, dict) else item for item in ai_items])


def _extract_canonical_ingredients_for_cache(analysis_result: Dict[str, Any]) -> List[str]:
    resolved = ((analysis_result.get("ingredient_resolution") or {}).get("resolved_ingredients") or [])
    canonical = _normalise_ingredient_list([
        item.get("canonical_inci") if isinstance(item, dict) else item
        for item in resolved
    ])
    if canonical:
        return canonical
    ai_items = ((analysis_result.get("ai_input") or {}).get("ingredients") or [])
    return _normalise_ingredient_list([
        item.get("canonical_inci") if isinstance(item, dict) else item
        for item in ai_items
    ])


def _save_completed_product_if_possible(analysis_result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Guarda código de barras + ingredientes finales. Nunca guarda la respuesta de Gemini."""
    if str(analysis_result.get("status") or "completed") != "completed":
        return None

    context = analysis_result.get("product_context")
    if not isinstance(context, dict) or not context.get("barcode"):
        return None

    try:
        _, _, public_product_response, upsert_product, validate_barcode = _load_product_cache()
        barcode = validate_barcode(str(context.get("barcode")))
        raw_ingredients = _extract_raw_ingredients_for_cache(analysis_result)
        canonical_ingredients = _extract_canonical_ingredients_for_cache(analysis_result)
        ingredients_for_storage = raw_ingredients or canonical_ingredients
        if not ingredients_for_storage:
            return {
                "status": "skipped",
                "reason": "no_ingredients",
                "barcode": barcode,
            }

        ingredients_text = context.get("ingredients_text") or ", ".join(raw_ingredients or canonical_ingredients)
        source = context.get("source") or "user_ocr"

        saved = upsert_product(
            barcode=barcode,
            source=source,
            product_name=context.get("product_name"),
            brands=context.get("brands"),
            source_url=None,
            image_url=context.get("image_url"),
            ingredients_text=ingredients_text,
            ingredients=ingredients_for_storage,
            canonical_ingredients=canonical_ingredients or None,
            metadata={
                "saved_from": "backend_analysis_completed",
                "analysis_id": analysis_result.get("analysis_id"),
            },
        )
        return {
            "status": "saved",
            "barcode": barcode,
            "source": saved.get("source"),
            "cached_product": public_product_response(saved),
        }
    except Exception as exc:
        return {
            "status": "error",
            "message": str(exc),
            "barcode": context.get("barcode"),
        }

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
        "product_context": _public_product_context(analysis),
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
    product_context = _public_product_context(confirmed)
    if product_context:
        response["product"] = product_context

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

    product_cache_result = _save_completed_product_if_possible(confirmed)
    if product_cache_result:
        response["product_cache"] = product_cache_result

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
    product_context = _public_product_context(analysis)
    if product_context:
        response["product"] = product_context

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

    product_cache_result = _save_completed_product_if_possible(analysis)
    if product_cache_result:
        response["product_cache"] = product_cache_result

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
            "/barcode/{barcode}",
            "/analyze-barcode",
            "/analyze",
            "/analyze-base64",
            "/confirm-ingredient",
            "/confirm-ingredients",
            "/score",
        ],
        "flow": {
            "barcode": "Primero se puede probar /barcode/{barcode} o /analyze-barcode para evitar OCR si Open Beauty Facts o la caché local tienen ingredientes.",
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



@app.get("/barcode/{barcode}")
def lookup_barcode(barcode: str, force_refresh: bool = False) -> Dict[str, Any]:
    """
    Busca un producto por código de barras.

    Orden:
      1. Caché local SQLite.
      2. Open Beauty Facts.
      3. Si no hay ingredientes, devuelve needs_ocr para continuar con foto/OCR.
    """
    try:
        lookup_product_by_barcode, _, public_product_response, _, validate_barcode = _load_product_cache()
        code = validate_barcode(barcode)
        result = lookup_product_by_barcode(code, force_refresh=force_refresh)
        if result.get("status") == "found":
            return public_product_response(result)
        return _barcode_needs_ocr_payload(code, result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ApiError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error interno: {exc}") from exc


@app.post("/analyze-barcode")
def analyze_barcode(request: AnalyzeBarcodeRequest) -> Dict[str, Any]:
    """
    Analiza un producto partiendo del código de barras.

    Si la caché local u Open Beauty Facts tienen ingredientes, se reutiliza el pipeline normal
    desde texto y se llama a Gemini cuando no haya dudas. Si no hay ingredientes, devuelve
    status=needs_ocr para que el frontend pase al flujo de foto.
    """
    try:
        lookup_product_by_barcode, _, public_product_response, _, validate_barcode = _load_product_cache()
        code = validate_barcode(request.barcode)
        product = lookup_product_by_barcode(
            code,
            force_refresh=request.force_refresh,
            timeout=request.openbeauty_timeout,
        )

        if product.get("status") != "found":
            return _barcode_needs_ocr_payload(code, product)

        ingredients_text = product.get("ingredients_text") or ", ".join(product.get("ingredients") or [])
        if not _clean_optional_text(ingredients_text):
            return _barcode_needs_ocr_payload(
                code,
                {
                    **product,
                    "status": "not_found",
                    "message": "Producto encontrado, pero no tiene una lista de ingredientes utilizable.",
                },
            )

        analysis = _run_analysis_internal(
            text=ingredients_text,
            psm=None,
            lang=DEFAULT_LANG,
            include_debug_context=request.include_debug_context,
        )
        analysis = _attach_product_context(
            analysis,
            barcode=code,
            lookup_product=product,
            source=product.get("source") or "openbeautyfacts",
            ingredients_text=ingredients_text,
            ingredients=product.get("ingredients") or [],
        )

        response = _build_analyze_response(
            analysis,
            score=request.score,
            mock=request.mock,
            model=request.model,
            max_ingredients=request.max_ingredients,
            max_input_chars=request.max_input_chars,
            include_review_image_base64=request.include_review_image_base64,
            include_debug_context=request.include_debug_context,
        )
        response["barcode_lookup"] = public_product_response(product)
        return response

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except NotFoundApiError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ApiError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error interno: {exc}") from exc


@app.post("/analyze")
async def analyze(
    image: Optional[UploadFile] = File(default=None),
    text: Optional[str] = Form(default=None),
    barcode: Optional[str] = Form(default=None),
    product_name: Optional[str] = Form(default=None),
    brands: Optional[str] = Form(default=None),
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
      - barcode: opcional; si se informa, se guarda la lista final en la caché local al terminar.
      - product_name / brands: opcionales para guardar metadatos si viene de OCR.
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
        analysis = _attach_product_context(
            analysis,
            barcode=_clean_optional_text(barcode),
            source="user_ocr",
            product_name=_clean_optional_text(product_name),
            brands=_clean_optional_text(brands),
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
        analysis = _attach_product_context(
            analysis,
            barcode=_clean_optional_text(request.barcode),
            source="user_ocr",
            product_name=_clean_optional_text(request.product_name),
            brands=_clean_optional_text(request.brands),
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
        if isinstance(pending.get("product_context"), dict) and not isinstance(confirmed.get("product_context"), dict):
            confirmed["product_context"] = pending["product_context"]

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
        if isinstance(pending.get("product_context"), dict) and not isinstance(confirmed.get("product_context"), dict):
            confirmed["product_context"] = pending["product_context"]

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
