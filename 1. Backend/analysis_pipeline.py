"""
analysis_pipeline.py
--------------------
Orquestador interno del backend para el TFG.

Une las piezas que ya tenemos:

    imagen recortada/manual o texto OCR
        ↓
    ocr_engine.py
        ↓
    ingredient_engine.py
        ↓
    ingredient_catalogue.json        -> resolución de nombres buenos
    ai_ingredient_catalogue.jsonl    -> documentos compactos para Gemini
        ↓
    analysis_pipeline_result.json    -> debug interno completo
    ai_input_compact.json            -> JSON limpio para ai_scorer.py / Gemini

Uso con imagen:
    python analysis_pipeline.py --image etiqueta_recortada.jpg

Uso con imagen recortada manualmente y PSM recomendado:
    python analysis_pipeline.py --image etiqueta_recortada.jpg --psm 6

Uso con imagen completa:
    python analysis_pipeline.py --image etiqueta.jpg --psm 11

Uso con texto ya extraído:
    python analysis_pipeline.py --text "Ingredients: Aqua, Glycerin, Parfum"

Requisitos:
    - ingredient_engine.py en la misma carpeta
    - ocr_engine.py en la misma carpeta si se usa --image
    - ingredient_catalogue.json generado con build_catalogue.py
    - ai_ingredient_catalogue.jsonl generado con build_ai_catalogue.py
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
import sys
import tempfile
import unicodedata
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CATALOGUE_PATH = BASE_DIR / "ingredient_catalogue.json"
DEFAULT_AI_CATALOGUE_PATH = BASE_DIR / "ai_ingredient_catalogue.jsonl"
DEFAULT_OUTPUT_PATH = BASE_DIR / "analysis_pipeline_result.json"
DEFAULT_AI_INPUT_OUTPUT_PATH = BASE_DIR / "ai_input_compact.json"
DEFAULT_REVIEW_OUTPUT_DIR = BASE_DIR / "review_outputs"

INITIAL_REVIEW_OPTIONS = 3
MANUAL_EXACT_ACCEPT_SCORE = 100.0
MANUAL_CONFIRMATION_MIN_SCORE = 95.0


# Garantiza que Python pueda importar módulos que estén en esta misma carpeta.
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


class PipelineError(RuntimeError):
    """Error controlado del pipeline."""


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _safe_list(value: Any, max_items: Optional[int] = None) -> List[Any]:
    if not isinstance(value, list):
        return []
    return value[:max_items] if max_items is not None else value


def clean_empty(value: Any) -> Any:
    """
    Elimina campos vacíos sin borrar valores informativos como False o 0.

    Se usa solo para la salida destinada a Gemini, no para modificar catálogos.
    """
    if isinstance(value, dict):
        cleaned: Dict[str, Any] = {}
        for key, item in value.items():
            cleaned_item = clean_empty(item)
            if cleaned_item in (None, "", [], {}):
                continue
            cleaned[key] = cleaned_item
        return cleaned

    if isinstance(value, list):
        cleaned_list = []
        for item in value:
            cleaned_item = clean_empty(item)
            if cleaned_item in (None, "", [], {}):
                continue
            cleaned_list.append(cleaned_item)
        return cleaned_list

    return value


def normalise_for_lookup(value: Any) -> str:
    """
    Normaliza nombres solo para búsquedas internas.

    No se incluye en el JSON final para Gemini.
    """
    try:
        from ingredient_engine import normalise_text

        return normalise_text(value)
    except Exception:
        if value is None:
            return ""
        text = str(value).strip()
        text = unicodedata.normalize("NFKD", text)
        text = "".join(char for char in text if not unicodedata.combining(char))
        text = text.replace("\u00a0", " ")
        text = text.upper()
        text = re.sub(r"[^A-Z0-9]+", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text


def _compact_record(record: Any, allowed_keys: Iterable[str], max_text_chars: int = 500) -> Dict[str, Any]:
    """Reduce un registro arbitrario a campos útiles para el JSON de debug."""
    if not isinstance(record, dict):
        return {}

    compact: Dict[str, Any] = {}
    for key in allowed_keys:
        value = record.get(key)
        if value in (None, "", [], {}):
            continue
        if isinstance(value, str) and len(value) > max_text_chars:
            value = value[:max_text_chars].rstrip() + "..."
        compact[key] = value
    return compact


def compact_context(context: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    Deja el contexto del ingrediente en un formato razonable para debug interno.

    Ojo: este NO es el JSON definitivo para Gemini. El JSON limpio para Gemini
    se construye después usando ai_ingredient_catalogue.jsonl.
    """
    if not isinstance(context, dict):
        return None

    regulatory_records = [
        _compact_record(
            record,
            allowed_keys=[
                "id",
                "annex",
                "regulation_class",
                "regulation_class_es",
                "has_use_conditions",
                "has_warnings",
                "has_concentration_limits",
                "requires_label_warning",
                "max_concentration_ready",
                "warnings_text",
                "use_conditions",
                "text",
            ],
            max_text_chars=650,
        )
        for record in _safe_list(context.get("regulatory_records"), max_items=4)
    ]
    regulatory_records = [record for record in regulatory_records if record]

    cosing_records = [
        _compact_record(
            record,
            allowed_keys=[
                "id",
                "inciName",
                "INCI name",
                "name",
                "function",
                "functions",
                "restriction",
                "description",
                "casNumber",
                "ecNumber",
                "phEurName",
            ],
            max_text_chars=350,
        )
        for record in _safe_list(context.get("cosing_records"), max_items=3)
    ]
    cosing_records = [record for record in cosing_records if record]

    return clean_empty(
        {
            "canonical_inci": context.get("canonical_inci"),
            "in_glossary": bool(context.get("in_glossary")),
            "has_cosing": bool(context.get("has_cosing")),
            "has_regulatory": bool(context.get("has_regulatory")),
            "functions": _safe_list(context.get("functions"), max_items=12),
            "annexes": _safe_list(context.get("annexes"), max_items=8),
            "cas_numbers": _safe_list(context.get("cas_numbers"), max_items=8),
            "ec_numbers": _safe_list(context.get("ec_numbers"), max_items=8),
            "classifications": _safe_list(context.get("classifications"), max_items=8),
            "cosing_records": cosing_records,
            "regulatory_records": regulatory_records,
        }
    )


def compact_resolved_ingredient(item: Dict[str, Any], include_context: bool = True) -> Dict[str, Any]:
    """Formato limpio por ingrediente para el JSON interno de debug."""
    compact: Dict[str, Any] = {
        "raw": item.get("raw"),
        "cleaned": item.get("cleaned"),
        "canonical_inci": item.get("canonical_inci"),
        "confidence": item.get("confidence"),
        "match_type": item.get("match_type"),
        "needs_review": bool(item.get("needs_review")),
    }

    # normalised_name se mantiene SOLO en el JSON de debug, no en el JSON para Gemini.
    if item.get("normalised_name"):
        compact["normalised_name"] = item.get("normalised_name")

    if item.get("ambiguous") is not None:
        compact["ambiguous"] = bool(item.get("ambiguous"))

    # Campos necesarios para el flujo incremental del frontend.
    for key in (
        "review_id",
        "ingredient_index",
        "original_raw",
        "manual_text",
        "confirmed_by_user",
        "user_decision_source",
        "review_mode",
        "manual_review_mode",
        "manual_resolution_status",
        "allow_not_found",
        "manual_candidate_rejected",
        "omitted_by_user",
        "skipped_for_scoring",
        "omitted_reason",
    ):
        if key in item:
            compact[key] = item.get(key)

    suggestions = item.get("suggestions") or []
    if suggestions:
        compact["suggestions"] = [
            clean_empty(
                {
                    "canonical_inci": suggestion.get("canonical_inci"),
                    "score": suggestion.get("score"),
                    "has_cosing": suggestion.get("has_cosing"),
                    "has_regulatory": suggestion.get("has_regulatory"),
                    "functions": _safe_list(suggestion.get("functions"), max_items=8),
                    "annexes": _safe_list(suggestion.get("annexes"), max_items=8),
                }
            )
            for suggestion in suggestions[:3]
            if isinstance(suggestion, dict)
        ]

    if include_context and item.get("context"):
        compact["context"] = compact_context(item.get("context"))

    return clean_empty(compact)


def compact_ocr_result(ocr_result: Optional[Dict[str, Any]], include_attempts: bool = False) -> Optional[Dict[str, Any]]:
    """Reduce la salida de ocr_engine.py para no guardar intentos enormes salvo que se pida."""
    if not isinstance(ocr_result, dict):
        return None

    compact: Dict[str, Any] = {
        "image_path": ocr_result.get("image_path"),
        "tesseract_version": ocr_result.get("tesseract_version"),
        "best_variant": ocr_result.get("best_variant"),
        "best_config": ocr_result.get("best_config"),
        "score": ocr_result.get("score"),
        "text": ocr_result.get("text") or "",
        "debug_dir": ocr_result.get("debug_dir"),
        "attempts_count": len(ocr_result.get("attempts") or []),
    }

    if include_attempts:
        attempts = ocr_result.get("attempts") or []
        compact["attempts"] = sorted(
            attempts,
            key=lambda item: item.get("score", 0),
            reverse=True,
        )[:8]

    return clean_empty(compact)


def run_ocr(
    image_path: str | Path,
    *,
    lang: str = "eng",
    tesseract_cmd: Optional[str] = None,
    debug: bool = False,
    psm: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Ejecuta ocr_engine.extract_text_from_image().

    Soporta dos escenarios:
    - ocr_engine.py nuevo con parámetro psm.
    - ocr_engine.py antiguo sin parámetro psm: se parchean temporalmente sus configs.
    """
    try:
        import ocr_engine
    except Exception as exc:  # pragma: no cover
        raise PipelineError(f"No se pudo importar ocr_engine.py: {exc}") from exc

    if not hasattr(ocr_engine, "extract_text_from_image"):
        raise PipelineError("ocr_engine.py no tiene la función extract_text_from_image().")

    extract_fn = ocr_engine.extract_text_from_image
    signature = inspect.signature(extract_fn)

    kwargs: Dict[str, Any] = {
        "image_path": image_path,
        "lang": lang,
        "tesseract_cmd": tesseract_cmd,
        "debug": debug,
    }

    if psm is not None and "psm" in signature.parameters:
        kwargs["psm"] = psm
        return extract_fn(**kwargs)

    if psm is not None and hasattr(ocr_engine, "DEFAULT_TESSERACT_CONFIGS"):
        old_configs = list(getattr(ocr_engine, "DEFAULT_TESSERACT_CONFIGS"))
        try:
            setattr(ocr_engine, "DEFAULT_TESSERACT_CONFIGS", [f"--oem 3 --psm {psm}"])
            return extract_fn(**kwargs)
        finally:
            setattr(ocr_engine, "DEFAULT_TESSERACT_CONFIGS", old_configs)

    return extract_fn(**kwargs)


def _psm_values_for_preprocessor(psm: Optional[int]) -> List[int]:
    """Devuelve los PSM que se usarán si image_preprocessor hace selección OCR."""
    if psm is not None:
        return [int(psm)]
    return [6, 11]


def preprocess_image_for_ocr(
    image_path: str | Path,
    *,
    lang: str = "eng",
    psm: Optional[int] = None,
    enabled: bool = True,
    debug: bool = False,
) -> tuple[Path, Dict[str, Any], Optional[Path]]:
    """
    Ejecuta image_preprocessor.py antes del OCR y devuelve la ruta que debe leer Tesseract.

    Se hace con fallback: si el preprocesador falla, el pipeline continúa con la imagen
    original y deja el error en metadata. Esto evita romper el backend por una mejora visual.
    """
    original_path = Path(image_path)
    metadata: Dict[str, Any] = {
        "enabled": bool(enabled),
        "applied": False,
        "fallback_to_original": False,
    }

    if not enabled:
        return original_path, metadata, None

    try:
        from image_preprocessor import preprocess_image_file  # type: ignore
    except Exception as exc:
        metadata.update(
            {
                "fallback_to_original": True,
                "error": f"No se pudo importar image_preprocessor.py: {exc}",
            }
        )
        return original_path, metadata, None

    temp_dir = Path(tempfile.gettempdir()) / "cosmetic_tfg_preprocessed"
    temp_dir.mkdir(parents=True, exist_ok=True)
    output_path = temp_dir / f"{uuid.uuid4().hex}_pre.png"

    try:
        preprocessed = preprocess_image_file(
            original_path,
            output_path=output_path,
            best=False,
            no_ocr_select=True,
            lang=lang,
            psm_values=_psm_values_for_preprocessor(psm),
        )
        metadata.update(
            {
                "applied": True,
                "variant": getattr(preprocessed, "variant", None),
                "score": getattr(preprocessed, "score", None),
                "metadata": getattr(preprocessed, "metadata", None),
            }
        )
        return output_path, clean_empty(metadata), output_path
    except Exception as exc:
        metadata.update(
            {
                "fallback_to_original": True,
                "error": f"No se pudo preprocesar la imagen: {exc}",
            }
        )
        if output_path.exists():
            try:
                output_path.unlink()
            except Exception:
                pass
        if debug:
            # En debug dejamos claro el error, pero aun así el flujo puede seguir con OCR original.
            metadata["debug_note"] = "El OCR se ejecutará con la imagen original."
        return original_path, clean_empty(metadata), None




def resolve_text(
    text: str,
    *,
    catalogue_path: str | Path = DEFAULT_CATALOGUE_PATH,
    include_context: bool = True,
) -> Dict[str, Any]:
    """Resuelve el texto OCR contra ingredient_catalogue.json."""
    try:
        from ingredient_engine import load_catalogue, resolve_ocr_text
    except Exception as exc:  # pragma: no cover
        raise PipelineError(f"No se pudo importar ingredient_engine.py: {exc}") from exc

    catalogue_path = Path(catalogue_path)
    if not catalogue_path.exists():
        raise PipelineError(
            f"No existe ingredient_catalogue.json en: {catalogue_path}\n"
            "Ejecuta build_catalogue.py o indica otra ruta con --catalogue."
        )

    catalogue = load_catalogue(catalogue_path)
    return resolve_ocr_text(text, catalogue, include_context=include_context)


def load_ai_catalogue_index(path: str | Path = DEFAULT_AI_CATALOGUE_PATH) -> Dict[str, Dict[str, Any]]:
    """
    Carga ai_ingredient_catalogue.jsonl y crea un índice por nombre normalizado.

    El JSONL se generó con build_ai_catalogue.py. Aquí no se manda entero a Gemini:
    solo se rescatan los documentos de los ingredientes detectados en el producto.
    """
    path = Path(path)
    if not path.exists():
        raise PipelineError(
            f"No existe ai_ingredient_catalogue.jsonl en: {path}\n"
            "Ejecuta build_ai_catalogue.py o indica otra ruta con --ai-catalogue."
        )

    index: Dict[str, Dict[str, Any]] = {}
    total = 0

    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise PipelineError(f"JSONL inválido en {path}, línea {line_number}: {exc}") from exc

            if not isinstance(record, dict):
                continue

            total += 1
            keys = {
                str(record.get("catalogue_key") or "").strip(),
                str(record.get("normalised_name") or "").strip(),
                normalise_for_lookup(record.get("canonical_inci")),
            }
            keys = {key for key in keys if key}

            for key in keys:
                # Si hubiera colisiones, nos quedamos con el primer registro.
                index.setdefault(key, record)

    if not index:
        raise PipelineError(f"No se pudo indexar ningún registro desde: {path}")

    return index


def extract_catalogue_sources_for_ai(record: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extrae solo los registros reales de CosIng XL y regulatory para Gemini.

    No incluye:
    - normalised_name
    - catalogue_key
    - source_presence
    - derived
    - evidence_text
    - glossary
    """
    if not isinstance(record, dict):
        return {}

    sources = record.get("sources") or {}

    cosing_xl = sources.get("cosing_xl") or []
    regulatory = sources.get("regulatory") or []

    return clean_empty(
        {
            "cosing_xl": cosing_xl,
            "regulatory": regulatory,
        }
    )


def compact_suggestions_for_ai(suggestions: Any, max_items: int = 3) -> List[Dict[str, Any]]:
    if not isinstance(suggestions, list):
        return []

    compact: List[Dict[str, Any]] = []
    for suggestion in suggestions[:max_items]:
        if not isinstance(suggestion, dict):
            continue
        compact.append(
            clean_empty(
                {
                    "canonical_inci": suggestion.get("canonical_inci"),
                    "score": suggestion.get("score"),
                    "has_cosing": suggestion.get("has_cosing"),
                    "has_regulatory": suggestion.get("has_regulatory"),
                }
            )
        )
    return compact


def build_gemini_ingredient_item(
    item: Dict[str, Any],
    ai_catalogue_index: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Construye un ingrediente listo para Gemini.

    Formato mínimo:
    - datos del OCR/resolución
    - registros reales CosIng XL
    - registros reales regulatory
    """
    canonical = item.get("canonical_inci")
    lookup_key = normalise_for_lookup(canonical)
    catalogue_record = ai_catalogue_index.get(lookup_key)

    ingredient_payload: Dict[str, Any] = {
        "raw_ocr": item.get("raw"),
        "canonical_inci": canonical,
        "confidence": item.get("confidence"),
        "match_type": item.get("match_type"),
        "needs_review": bool(item.get("needs_review")),
    }

    suggestions = compact_suggestions_for_ai(item.get("suggestions"))
    if item.get("needs_review") and suggestions:
        ingredient_payload["suggestions"] = suggestions

    if catalogue_record:
        ingredient_payload.update(extract_catalogue_sources_for_ai(catalogue_record))

    return clean_empty(ingredient_payload)

def build_ai_input(
    resolved_result: Dict[str, Any],
    *,
    ai_catalogue_index: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Construye el JSON mínimo que recibirá ai_scorer.py / Gemini.

    Los ingredientes marcados por el usuario como "not_found" se registran para
    bajar la confianza, pero no se usan como ingredientes puntuables.
    """
    resolved_items = resolved_result.get("resolved_ingredients") or []

    scorable_items = [
        item
        for item in resolved_items
        if isinstance(item, dict)
        and item.get("canonical_inci")
        and not item.get("omitted_by_user")
        and not item.get("skipped_for_scoring")
    ]

    ingredients = [
        build_gemini_ingredient_item(item, ai_catalogue_index)
        for item in scorable_items
    ]

    missing_catalogue_documents = sum(
        1
        for item in scorable_items
        if item.get("canonical_inci") and normalise_for_lookup(item.get("canonical_inci")) not in ai_catalogue_index
    )

    review_items = [
        item
        for item in resolved_items
        if isinstance(item, dict)
        and item.get("needs_review")
        and not item.get("omitted_by_user")
        and not item.get("skipped_for_scoring")
    ]
    unresolved_items = [
        item
        for item in resolved_items
        if isinstance(item, dict)
        and not item.get("canonical_inci")
        and not item.get("needs_review")
        and not item.get("omitted_by_user")
        and not item.get("skipped_for_scoring")
    ]
    omitted_by_user = [
        clean_empty(
            {
                "raw": item.get("original_raw") or item.get("raw"),
                "manual_text": item.get("manual_text"),
                "reason": item.get("omitted_reason") or "user_marked_not_found",
            }
        )
        for item in resolved_items
        if isinstance(item, dict) and (item.get("omitted_by_user") or item.get("skipped_for_scoring"))
    ]

    return clean_empty(
        {
            "task": "cosmetic_product_scoring",
            "counts": {
                "detected_ingredients": len(resolved_result.get("parsed_ingredients") or []),
                "resolved_ingredients": len(ingredients),
                "needs_review": len(review_items),
                "unresolved": len(unresolved_items),
                "omitted_by_user": len(omitted_by_user),
                "missing_catalogue_documents": missing_catalogue_documents,
            },
            "ingredients": ingredients,
            "omitted_ingredients": omitted_by_user,
        }
    )


def _review_options_for_item(item: Dict[str, Any], max_options: int = INITIAL_REVIEW_OPTIONS) -> List[Dict[str, Any]]:
    """Crea las 3 opciones reales que el frontend puede mostrar para un ingrediente dudoso."""
    options: List[Dict[str, Any]] = []
    seen: set[str] = set()

    def add_option(
        *,
        canonical_inci: Optional[str],
        score: Any = None,
        source: str,
        has_cosing: Any = None,
        has_regulatory: Any = None,
        functions: Any = None,
        annexes: Any = None,
    ) -> None:
        if not canonical_inci:
            return
        key = normalise_for_lookup(canonical_inci)
        if not key or key in seen:
            return
        seen.add(key)
        options.append(
            clean_empty(
                {
                    "canonical_inci": canonical_inci,
                    "score": score,
                    "source": source,
                    "has_cosing": has_cosing,
                    "has_regulatory": has_regulatory,
                    "functions": _safe_list(functions, max_items=8),
                    "annexes": _safe_list(annexes, max_items=8),
                }
            )
        )

    add_option(
        canonical_inci=item.get("canonical_inci"),
        score=item.get("confidence"),
        source="proposed",
    )

    for suggestion in _safe_list(item.get("suggestions"), max_items=10):
        if not isinstance(suggestion, dict):
            continue
        add_option(
            canonical_inci=suggestion.get("canonical_inci"),
            score=suggestion.get("score"),
            source="suggestion",
            has_cosing=suggestion.get("has_cosing"),
            has_regulatory=suggestion.get("has_regulatory"),
            functions=suggestion.get("functions"),
            annexes=suggestion.get("annexes"),
        )
        if len(options) >= max_options:
            break

    return options[:max_options]


def _highlight_output_path(image_path: Optional[str | Path] = None) -> Path:
    stem = Path(image_path).stem if image_path else "text"
    safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_") or "image"
    return DEFAULT_REVIEW_OUTPUT_DIR / f"{safe_stem}_{uuid.uuid4().hex[:10]}_review.png"


def build_doubtful_highlight(
    *,
    ocr_result: Optional[Dict[str, Any]],
    resolved_result: Dict[str, Any],
    image_path: Optional[str | Path],
    lang: str = "eng",
    output_path: Optional[str | Path] = None,
) -> Optional[Dict[str, Any]]:
    """Genera la imagen resaltada de ingredientes dudosos usando ocr_engine.py."""
    if not isinstance(ocr_result, dict):
        return None

    try:
        import ocr_engine
    except Exception:
        return None

    build_fn = getattr(ocr_engine, "build_doubtful_highlight_image", None)
    if build_fn is None:
        return None

    target_path = Path(output_path) if output_path else _highlight_output_path(image_path)
    try:
        return build_fn(
            ocr_result=ocr_result,
            resolved=resolved_result,
            output_path=target_path,
            lang=lang,
        )
    except Exception as exc:
        return {
            "image_path": None,
            "error": str(exc),
            "items": [],
            "total_doubtful": 0,
            "matched_boxes": 0,
        }


def _previous_review_items_by_ingredient_index(previous_review: Optional[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    previous: Dict[int, Dict[str, Any]] = {}
    if not isinstance(previous_review, dict):
        return previous
    for item in previous_review.get("items") or []:
        if not isinstance(item, dict):
            continue
        try:
            idx = int(item.get("ingredient_index"))
        except Exception:
            continue
        previous[idx] = item
    return previous


def _review_mode_for_item(item: Dict[str, Any]) -> str:
    mode = str(item.get("review_mode") or item.get("manual_review_mode") or "").strip()
    if mode:
        return mode
    if item.get("manual_resolution_status") == "confirmation":
        return "manual_confirmation"
    if item.get("allow_not_found"):
        return "manual_options"
    return "initial_options"


def build_review_payload(
    *,
    resolved_result: Dict[str, Any],
    ocr_result: Optional[Dict[str, Any]],
    image_path: Optional[str | Path],
    lang: str = "eng",
    highlight_output_path: Optional[str | Path] = None,
    previous_review: Optional[Dict[str, Any]] = None,
    only_next: bool = False,
) -> Dict[str, Any]:
    """
    Construye el paquete que verá el frontend cuando hay dudas.

    Para el flujo incremental se puede usar only_next=True: en ese caso se devuelve
    solo la siguiente duda, aunque se conserva total_pending.
    """
    resolved_items = [
        item
        for item in (resolved_result.get("resolved_ingredients") or [])
        if isinstance(item, dict)
    ]
    doubtful_items = [
        item
        for item in resolved_items
        if (item.get("needs_review") or not item.get("canonical_inci"))
        and not item.get("omitted_by_user")
        and not item.get("skipped_for_scoring")
    ]

    highlight = None
    if doubtful_items:
        highlight = build_doubtful_highlight(
            ocr_result=ocr_result,
            resolved_result=resolved_result,
            image_path=image_path,
            lang=lang,
            output_path=highlight_output_path,
        )

    if not isinstance(highlight, dict) and isinstance(previous_review, dict):
        highlight = previous_review.get("highlight") if isinstance(previous_review.get("highlight"), dict) else None
        if not isinstance(highlight, dict) and previous_review.get("highlight_image_path"):
            highlight = {"image_path": previous_review.get("highlight_image_path")}

    highlight_items_by_review_number: Dict[int, Dict[str, Any]] = {}
    if isinstance(highlight, dict):
        for match in highlight.get("items") or []:
            if isinstance(match, dict) and match.get("index") is not None:
                try:
                    highlight_items_by_review_number[int(match["index"])] = match
                except Exception:
                    continue

    previous_items = _previous_review_items_by_ingredient_index(previous_review)

    all_review_items: List[Dict[str, Any]] = []
    review_id = 0
    for original_index, item in enumerate(resolved_items):
        if not (
            (item.get("needs_review") or not item.get("canonical_inci"))
            and not item.get("omitted_by_user")
            and not item.get("skipped_for_scoring")
        ):
            continue
        review_id += 1
        previous_item = previous_items.get(original_index, {})
        previous_highlight = previous_item.get("highlight") if isinstance(previous_item, dict) else None
        highlight_match = highlight_items_by_review_number.get(review_id, {})
        if not highlight_match and isinstance(previous_highlight, dict):
            highlight_match = previous_highlight

        mode = _review_mode_for_item(item)
        options = _review_options_for_item(item)
        review_item: Dict[str, Any] = {
            "review_id": review_id,
            "ingredient_index": original_index,
            "mode": mode,
            "raw": item.get("raw"),
            "original_raw": item.get("original_raw"),
            "manual_text": item.get("manual_text"),
            "cleaned": item.get("cleaned"),
            "proposed_canonical_inci": item.get("canonical_inci"),
            "confidence": item.get("confidence"),
            "match_type": item.get("match_type"),
            "ambiguous": bool(item.get("ambiguous")),
            "unresolved": not bool(item.get("canonical_inci")),
            "options": options,
            "allow_manual_text": mode == "initial_options",
            "allow_not_found": bool(item.get("allow_not_found") or mode == "manual_options"),
            "highlight": {
                "matched": highlight_match.get("matched"),
                "label": highlight_match.get("label") or str(review_id),
                "color_hex": highlight_match.get("color_hex"),
                "box": highlight_match.get("box"),
                "match_score": highlight_match.get("match_score"),
                "match_source": highlight_match.get("match_source"),
            },
        }

        if mode == "manual_confirmation":
            review_item["question"] = "¿Te refieres a este ingrediente?"
            review_item["confirmation"] = clean_empty(
                {
                    "candidate_canonical_inci": item.get("canonical_inci"),
                    "confidence": item.get("confidence"),
                    "accept_decision": {
                        "review_id": review_id,
                        "source": "selected_option",
                        "selected_canonical_inci": item.get("canonical_inci"),
                    },
                    "reject_decision": {
                        "review_id": review_id,
                        "action": "reject_manual_candidate",
                    },
                }
            )

        if mode == "manual_options":
            review_item["not_found_decision"] = {
                "review_id": review_id,
                "action": "not_found",
            }

        all_review_items.append(clean_empty(review_item))

    visible_items = all_review_items[:1] if only_next else all_review_items
    first_mode = visible_items[0].get("mode") if visible_items else None

    return clean_empty(
        {
            "required": bool(all_review_items),
            "mode": first_mode or "initial_options",
            "total": len(visible_items),
            "total_pending": len(all_review_items),
            "instructions": (
                "El frontend debe mostrar una duda cada vez. "
                "En initial_options añade como cuarta opción escribir manualmente. "
                "En manual_confirmation muestra Sí/No. "
                "En manual_options muestra las 3 opciones y permite action=not_found."
            ),
            "highlight_image_path": (
                highlight.get("image_path") if isinstance(highlight, dict) else None
            ) or (previous_review or {}).get("highlight_image_path"),
            "highlight": highlight,
            "next_review_item": visible_items[0] if visible_items else None,
            "items": visible_items,
        }
    )


def _load_catalogue_for_confirmation(catalogue_path: str | Path) -> Dict[str, Dict[str, Any]]:
    try:
        from ingredient_engine import load_catalogue
    except Exception as exc:  # pragma: no cover
        raise PipelineError(f"No se pudo importar ingredient_engine.py: {exc}") from exc
    return load_catalogue(Path(catalogue_path))


def _lookup_context_if_possible(value: str, catalogue: Dict[str, Dict[str, Any]], include_context: bool) -> Optional[Dict[str, Any]]:
    if not include_context:
        return None
    try:
        from ingredient_engine import lookup_ingredient
        return lookup_ingredient(value, catalogue)
    except Exception:
        return None


def _selected_canonical_from_decision(decision: Dict[str, Any]) -> Optional[str]:
    for key in ("selected_canonical_inci", "canonical_inci"):
        value = decision.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    source = str(decision.get("source") or "").strip().lower()
    if source in {"selected_option", "option", "canonical", "selected"}:
        for key in ("value", "text"):
            value = decision.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return None


def _manual_text_from_decision(decision: Dict[str, Any]) -> Optional[str]:
    for key in ("manual_text", "manual_inci"):
        value = decision.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    source = str(decision.get("source") or decision.get("action") or "").strip().lower()
    if source in {"manual", "custom", "typed", "text"}:
        for key in ("value", "text"):
            value = decision.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return None


def _accept_current_proposal(current_item: Dict[str, Any], *, review_id: int, catalogue: Dict[str, Dict[str, Any]], include_context: bool) -> Dict[str, Any]:
    canonical = current_item.get("canonical_inci")
    if not isinstance(canonical, str) or not canonical.strip():
        raise PipelineError("No se puede aceptar la propuesta principal porque no hay canonical_inci propuesto.")
    return _confirm_selected_canonical(canonical, current_item, review_id=review_id, catalogue=catalogue, include_context=include_context, source="accept")


def _confirm_selected_canonical(
    canonical: str,
    current_item: Dict[str, Any],
    *,
    review_id: int,
    catalogue: Dict[str, Dict[str, Any]],
    include_context: bool,
    source: str = "selected_option",
) -> Dict[str, Any]:
    """Acepta una opción que ya venía del backend; no vuelve a hacer fuzzy."""
    canonical = str(canonical or "").strip()
    if not canonical:
        raise PipelineError("La opción seleccionada está vacía.")

    normalised = normalise_for_lookup(canonical)
    entry = catalogue.get(normalised)
    official_canonical = entry.get("canonical_inci") if isinstance(entry, dict) and entry.get("canonical_inci") else canonical

    item = dict(current_item)
    item.update(
        {
            "raw": current_item.get("raw") or current_item.get("original_raw") or canonical,
            "cleaned": canonical,
            "normalised": normalise_for_lookup(official_canonical),
            "normalised_name": normalise_for_lookup(official_canonical),
            "canonical_inci": official_canonical,
            "confidence": 100.0,
            "match_type": "user_selected_option" if source != "accept" else "user_accepted_proposal",
            "needs_review": False,
            "ambiguous": False,
            "confirmed_by_user": True,
            "review_id": review_id,
            "original_raw": current_item.get("original_raw") or current_item.get("raw"),
            "user_decision_source": source,
        }
    )
    item.pop("review_mode", None)
    item.pop("manual_review_mode", None)
    item.pop("allow_not_found", None)
    item.pop("manual_resolution_status", None)
    item.pop("skipped_for_scoring", None)
    item.pop("omitted_by_user", None)

    context = _lookup_context_if_possible(official_canonical, catalogue, include_context)
    if context:
        item["context"] = context
    return item


def _resolve_manual_text(
    manual_text: str,
    current_item: Dict[str, Any],
    *,
    review_id: int,
    catalogue: Dict[str, Dict[str, Any]],
    include_context: bool,
) -> Dict[str, Any]:
    """
    Aplica la regla final para texto manual:
      - 100%: acepta directo.
      - 95-100: pide confirmación Sí/No.
      - <95: muestra 3 opciones + ingrediente no encontrado.
    """
    try:
        from ingredient_engine import resolve_ingredient
    except Exception as exc:  # pragma: no cover
        raise PipelineError(f"No se pudo importar ingredient_engine.py: {exc}") from exc

    manual_text = str(manual_text or "").strip()
    if not manual_text:
        raise PipelineError("manual_text está vacío.")

    resolved = resolve_ingredient(manual_text, catalogue, max_suggestions=INITIAL_REVIEW_OPTIONS)
    confidence = float(resolved.get("confidence") or 0.0)
    canonical = resolved.get("canonical_inci")

    base = dict(resolved)
    base.update(
        {
            "raw": current_item.get("raw") or current_item.get("original_raw") or manual_text,
            "original_raw": current_item.get("original_raw") or current_item.get("raw"),
            "cleaned": manual_text,
            "manual_text": manual_text,
            "review_id": review_id,
            "confirmed_by_user": False,
            "user_decision_source": "manual",
        }
    )

    if canonical and confidence >= MANUAL_EXACT_ACCEPT_SCORE:
        base.update(
            {
                "needs_review": False,
                "ambiguous": False,
                "match_type": "user_manual_exact",
                "confirmed_by_user": True,
            }
        )
        context = _lookup_context_if_possible(str(canonical), catalogue, include_context)
        if context:
            base["context"] = context
        return base

    if canonical and confidence >= MANUAL_CONFIRMATION_MIN_SCORE:
        base.update(
            {
                "needs_review": True,
                "review_mode": "manual_confirmation",
                "manual_review_mode": "manual_confirmation",
                "manual_resolution_status": "confirmation",
                "allow_not_found": False,
                "match_type": f"manual_candidate_{base.get('match_type') or 'fuzzy'}",
            }
        )
        return base

    base.update(
        {
            "needs_review": True,
            "review_mode": "manual_options",
            "manual_review_mode": "manual_options",
            "manual_resolution_status": "low_confidence_options",
            "allow_not_found": True,
            "match_type": f"manual_low_confidence_{base.get('match_type') or 'fuzzy'}",
        }
    )
    return base


def _reject_manual_candidate(current_item: Dict[str, Any], *, review_id: int) -> Dict[str, Any]:
    item = dict(current_item)
    item.update(
        {
            "needs_review": True,
            "review_id": review_id,
            "review_mode": "manual_options",
            "manual_review_mode": "manual_options",
            "manual_resolution_status": "rejected_confirmation_options",
            "allow_not_found": True,
            "manual_candidate_rejected": True,
        }
    )
    return item


def _mark_not_found(current_item: Dict[str, Any], *, review_id: int) -> Dict[str, Any]:
    """Marca el ingrediente como omitido por el usuario para que no bloquee Gemini."""
    return clean_empty(
        {
            **dict(current_item),
            "raw": current_item.get("raw") or current_item.get("original_raw"),
            "original_raw": current_item.get("original_raw") or current_item.get("raw"),
            "canonical_inci": None,
            "confidence": 0.0,
            "match_type": "user_marked_not_found",
            "needs_review": False,
            "ambiguous": False,
            "review_id": review_id,
            "confirmed_by_user": True,
            "omitted_by_user": True,
            "skipped_for_scoring": True,
            "omitted_reason": "user_marked_not_found",
            "user_decision_source": "not_found",
        }
    )


def _pending_review_pairs(resolved_items: List[Dict[str, Any]]) -> List[tuple[int, int, Dict[str, Any]]]:
    pairs: List[tuple[int, int, Dict[str, Any]]] = []
    review_id = 0
    for ingredient_index, item in enumerate(resolved_items):
        if (
            (item.get("needs_review") or not item.get("canonical_inci"))
            and not item.get("omitted_by_user")
            and not item.get("skipped_for_scoring")
        ):
            review_id += 1
            pairs.append((review_id, ingredient_index, item))
    return pairs


def _apply_one_decision_to_items(
    resolved_items: List[Dict[str, Any]],
    decision: Dict[str, Any],
    *,
    catalogue: Dict[str, Dict[str, Any]],
    include_context: bool,
) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    if not isinstance(decision, dict):
        raise PipelineError("decision debe ser un objeto JSON.")
    try:
        target_review_id = int(decision.get("review_id"))
    except Exception as exc:
        raise PipelineError("decision.review_id es obligatorio y debe ser un número.") from exc

    pairs = _pending_review_pairs(resolved_items)
    pair = next((entry for entry in pairs if entry[0] == target_review_id), None)
    if pair is None:
        raise PipelineError(f"No hay ninguna duda pendiente con review_id={target_review_id}. Usa el review_id devuelto en next_review_item.")

    review_id, ingredient_index, current_item = pair
    action = str(decision.get("action") or "").strip().lower()
    selected_canonical = _selected_canonical_from_decision(decision)
    manual_text = _manual_text_from_decision(decision)

    if action in {"not_found", "ingredient_not_found", "missing"}:
        new_item = _mark_not_found(current_item, review_id=review_id)
        applied_type = "not_found"
    elif action in {"reject_manual_candidate", "reject", "no"}:
        new_item = _reject_manual_candidate(current_item, review_id=review_id)
        applied_type = "reject_manual_candidate"
    elif selected_canonical:
        new_item = _confirm_selected_canonical(
            selected_canonical,
            current_item,
            review_id=review_id,
            catalogue=catalogue,
            include_context=include_context,
            source="selected_option",
        )
        applied_type = "selected_option"
    elif manual_text:
        new_item = _resolve_manual_text(
            manual_text,
            current_item,
            review_id=review_id,
            catalogue=catalogue,
            include_context=include_context,
        )
        applied_type = "manual_text"
    elif action in {"accept", "accepted", "proposed", "confirm", "confirmed", "yes", "si", "sí"}:
        new_item = _accept_current_proposal(
            current_item,
            review_id=review_id,
            catalogue=catalogue,
            include_context=include_context,
        )
        applied_type = "accept"
    else:
        raise PipelineError(
            "Decisión no entendida. Usa selected_canonical_inci, manual_text, action=accept, "
            "action=reject_manual_candidate o action=not_found."
        )

    final_items = [dict(item) for item in resolved_items]
    final_items[ingredient_index] = new_item
    metadata = {
        "review_id": review_id,
        "ingredient_index": ingredient_index,
        "applied_type": applied_type,
        "result_needs_review": bool(new_item.get("needs_review")),
        "result_review_mode": _review_mode_for_item(new_item) if new_item.get("needs_review") else None,
        "result_canonical_inci": new_item.get("canonical_inci"),
        "omitted_by_user": bool(new_item.get("omitted_by_user")),
    }
    return final_items, clean_empty(metadata)


def _rebuild_after_review(
    *,
    pending_analysis: Dict[str, Any],
    final_items: List[Dict[str, Any]],
    catalogue_path: str | Path,
    ai_catalogue_path: str | Path,
    include_context: bool,
    review_applied: Dict[str, Any],
    only_next_review_item: bool = True,
) -> Dict[str, Any]:
    ingredient_resolution = pending_analysis.get("ingredient_resolution") or {}
    resolved_result = {
        "parsed_ingredients": ingredient_resolution.get("parsed_ingredients") or [item.get("raw") for item in final_items],
        "resolved_ingredients": final_items,
    }
    resolved_result["total_parsed"] = len(final_items)
    resolved_result["total_resolved"] = sum(
        1
        for item in final_items
        if item.get("canonical_inci") and not item.get("omitted_by_user") and not item.get("skipped_for_scoring")
    )
    resolved_result["total_needs_review"] = sum(
        1
        for item in final_items
        if item.get("needs_review") and not item.get("omitted_by_user") and not item.get("skipped_for_scoring")
    )
    resolved_result["total_omitted_by_user"] = sum(1 for item in final_items if item.get("omitted_by_user") or item.get("skipped_for_scoring"))

    ai_catalogue_index = load_ai_catalogue_index(ai_catalogue_path)
    ai_input = build_ai_input(resolved_result, ai_catalogue_index=ai_catalogue_index)
    quality = quality_summary(resolved_result)
    status = "needs_review" if quality.get("review_required") else "completed"
    analysis_id = str(pending_analysis.get("analysis_id") or uuid.uuid4().hex)

    result: Dict[str, Any] = {
        "status": status,
        "created_at": _now_iso(),
        "analysis_id": analysis_id,
        "input": {
            **(pending_analysis.get("input") or {}),
            "confirmed_from_analysis": pending_analysis.get("analysis_id") or pending_analysis.get("id"),
            "catalogue_path": str(catalogue_path),
            "ai_catalogue_path": str(ai_catalogue_path),
        },
        "ocr": pending_analysis.get("ocr"),
        "ingredient_resolution": {
            "parsed_ingredients": resolved_result.get("parsed_ingredients") or [],
            "resolved_ingredients": [
                compact_resolved_ingredient(item, include_context=include_context)
                for item in final_items
                if isinstance(item, dict)
            ],
        },
        "quality": quality,
        "review_applied": review_applied,
        "ai_input": ai_input if status == "completed" else None,
    }

    if status == "needs_review":
        result["tentative_ai_input"] = ai_input
        result["review"] = build_review_payload(
            resolved_result=resolved_result,
            ocr_result=None,
            image_path=None,
            lang=str((pending_analysis.get("input") or {}).get("lang") or "eng"),
            previous_review=pending_analysis.get("review"),
            only_next=only_next_review_item,
        )

    return clean_empty(result)


def apply_review_decision(
    pending_analysis: Dict[str, Any],
    decision: Dict[str, Any],
    *,
    catalogue_path: str | Path = DEFAULT_CATALOGUE_PATH,
    ai_catalogue_path: str | Path = DEFAULT_AI_CATALOGUE_PATH,
    include_context: bool = False,
) -> Dict[str, Any]:
    """
    Aplica una sola decisión de usuario y devuelve:
      - completed, si ya no quedan dudas;
      - needs_review con solo la siguiente duda, si aún queda algo pendiente.
    """
    if not isinstance(pending_analysis, dict):
        raise PipelineError("pending_analysis debe ser un diccionario.")

    ingredient_resolution = pending_analysis.get("ingredient_resolution") or {}
    resolved_items = [
        item
        for item in (ingredient_resolution.get("resolved_ingredients") or [])
        if isinstance(item, dict)
    ]
    if not resolved_items:
        raise PipelineError("No encuentro ingredientes resueltos en el análisis pendiente.")

    catalogue = _load_catalogue_for_confirmation(catalogue_path)
    final_items, applied_meta = _apply_one_decision_to_items(
        resolved_items,
        decision,
        catalogue=catalogue,
        include_context=include_context,
    )

    return _rebuild_after_review(
        pending_analysis=pending_analysis,
        final_items=final_items,
        catalogue_path=catalogue_path,
        ai_catalogue_path=ai_catalogue_path,
        include_context=include_context,
        review_applied={
            "received_decisions": 1,
            "applied_decisions": 1,
            "incremental": True,
            "last_decision": applied_meta,
        },
        only_next_review_item=True,
    )


def apply_review_decisions(
    pending_analysis: Dict[str, Any],
    decisions: List[Dict[str, Any]],
    *,
    catalogue_path: str | Path = DEFAULT_CATALOGUE_PATH,
    ai_catalogue_path: str | Path = DEFAULT_AI_CATALOGUE_PATH,
    include_context: bool = False,
) -> Dict[str, Any]:
    """
    Compatibilidad con /confirm-ingredients en lote.

    Aplica las decisiones secuencialmente. Para el frontend final se recomienda
    apply_review_decision / POST /confirm-ingredient, porque trabaja duda por duda.
    """
    if not isinstance(decisions, list):
        raise PipelineError("decisions debe ser una lista de objetos.")

    current = pending_analysis
    applied = 0
    last_result = pending_analysis
    for decision in decisions:
        if not isinstance(decision, dict):
            continue
        last_result = apply_review_decision(
            current,
            decision,
            catalogue_path=catalogue_path,
            ai_catalogue_path=ai_catalogue_path,
            include_context=include_context,
        )
        applied += 1
        current = last_result
        if last_result.get("status") == "completed":
            break

    if applied == 0:
        raise PipelineError("No se recibió ninguna decisión válida.")

    review_applied = dict(last_result.get("review_applied") or {})
    review_applied.update({"received_decisions": len(decisions), "applied_decisions": applied})
    last_result["review_applied"] = review_applied
    return clean_empty(last_result)


def quality_summary(resolved_result: Dict[str, Any]) -> Dict[str, Any]:
    """Resumen rápido para saber si el resultado es usable."""
    resolved_items = [
        item
        for item in (resolved_result.get("resolved_ingredients") or [])
        if isinstance(item, dict)
    ]

    total_parsed = int(resolved_result.get("total_parsed") or len(resolved_items) or 0)
    omitted_by_user = sum(1 for item in resolved_items if item.get("omitted_by_user") or item.get("skipped_for_scoring"))
    total_review = sum(
        1
        for item in resolved_items
        if item.get("needs_review") and not item.get("omitted_by_user") and not item.get("skipped_for_scoring")
    )
    total_resolved = sum(
        1
        for item in resolved_items
        if item.get("canonical_inci") and not item.get("omitted_by_user") and not item.get("skipped_for_scoring")
    )
    unresolved = sum(
        1
        for item in resolved_items
        if not item.get("canonical_inci")
        and not item.get("needs_review")
        and not item.get("omitted_by_user")
        and not item.get("skipped_for_scoring")
    )

    scorable_detected = max(total_parsed - omitted_by_user, 0)
    resolution_rate = round(total_resolved / scorable_detected, 3) if scorable_detected else 0.0
    review_rate = round(total_review / scorable_detected, 3) if scorable_detected else 0.0

    warnings: List[str] = []
    if total_parsed == 0:
        warnings.append("No se han detectado ingredientes en el texto.")
    if unresolved > 0:
        warnings.append(f"Hay {unresolved} ingrediente(s) sin resolver.")
    if total_review > 0:
        warnings.append(f"Hay {total_review} ingrediente(s) marcados para revisión.")
    if omitted_by_user > 0:
        warnings.append(f"Hay {omitted_by_user} ingrediente(s) omitido(s) por el usuario; baja la confianza final.")
    if scorable_detected > 0 and resolution_rate < 0.7:
        warnings.append("La tasa de resolución es baja; conviene revisar OCR o recorte.")

    review_required = bool(total_review or unresolved)

    return {
        "total_parsed": total_parsed,
        "total_resolved": total_resolved,
        "total_needs_review": total_review,
        "total_unresolved": unresolved,
        "total_omitted_by_user": omitted_by_user,
        "scorable_detected_ingredients": scorable_detected,
        "resolution_rate": resolution_rate,
        "review_rate": review_rate,
        "review_required": review_required,
        "usable_for_scoring": total_resolved > 0 and resolution_rate >= 0.5,
        "ready_for_ai_scoring": bool(total_resolved > 0 and resolution_rate >= 0.5 and not review_required),
        "warnings": warnings,
    }


def run_analysis(
    *,
    image_path: Optional[str | Path] = None,
    text: Optional[str] = None,
    catalogue_path: str | Path = DEFAULT_CATALOGUE_PATH,
    ai_catalogue_path: str | Path = DEFAULT_AI_CATALOGUE_PATH,
    lang: str = "eng",
    tesseract_cmd: Optional[str] = None,
    debug: bool = False,
    psm: Optional[int] = None,
    include_context: bool = False,
    include_ocr_attempts: bool = False,
    use_image_preprocessor: bool = True,
    review_image_output_path: Optional[str | Path] = None,
    build_tentative_ai_input: bool = True,
) -> Dict[str, Any]:
    """
    Función principal importable desde backend_api.py.

    Se puede llamar con imagen o con texto. Si se pasan ambos, se prioriza text.
    """
    if not text and not image_path:
        raise PipelineError("Debes pasar image_path o text.")

    ocr_result: Optional[Dict[str, Any]] = None
    source_text = text or ""
    preprocessor: Dict[str, Any] = {"enabled": bool(use_image_preprocessor), "applied": False}
    temp_preprocessed_path: Optional[Path] = None
    ocr_image_path: Optional[Path] = Path(image_path) if image_path else None

    try:
        if not source_text:
            if image_path is None:
                raise PipelineError("Debes pasar image_path o text.")

            ocr_image_path, preprocessor, temp_preprocessed_path = preprocess_image_for_ocr(
                image_path,
                lang=lang,
                psm=psm,
                enabled=use_image_preprocessor,
                debug=debug,
            )

            ocr_result = run_ocr(
                image_path=ocr_image_path,
                lang=lang,
                tesseract_cmd=tesseract_cmd,
                debug=debug,
                psm=psm,
            )
            source_text = ocr_result.get("text") or ""

        resolved_result = resolve_text(
            source_text,
            catalogue_path=catalogue_path,
            include_context=include_context,
        )

        quality = quality_summary(resolved_result)
        review_required = bool(quality.get("review_required"))

        ai_input: Optional[Dict[str, Any]] = None
        tentative_ai_input: Optional[Dict[str, Any]] = None
        if not review_required or build_tentative_ai_input:
            ai_catalogue_index = load_ai_catalogue_index(ai_catalogue_path)
            built_ai_input = build_ai_input(
                resolved_result,
                ai_catalogue_index=ai_catalogue_index,
            )
            if review_required:
                tentative_ai_input = built_ai_input
            else:
                ai_input = built_ai_input

        review_payload = None
        if review_required:
            review_payload = build_review_payload(
                resolved_result=resolved_result,
                ocr_result=ocr_result,
                image_path=image_path,
                lang=lang,
                highlight_output_path=review_image_output_path,
            )

        result = {
            "status": "needs_review" if review_required else "completed",
            "created_at": _now_iso(),
            "analysis_id": uuid.uuid4().hex,
            "input": {
                "mode": "text" if text else "image",
                "image_path": str(image_path) if image_path else None,
                "ocr_image_path": str(ocr_image_path) if (ocr_image_path and temp_preprocessed_path is None) else None,
                "ocr_used_preprocessed_image": bool(temp_preprocessed_path is not None),
                "catalogue_path": str(catalogue_path),
                "ai_catalogue_path": str(ai_catalogue_path),
                "lang": lang,
                "psm": psm,
                "include_context_debug": include_context,
                "image_preprocessor": preprocessor,
            },
            "ocr": compact_ocr_result(ocr_result, include_attempts=include_ocr_attempts),
            "ingredient_resolution": {
                "parsed_ingredients": resolved_result.get("parsed_ingredients") or [],
                "resolved_ingredients": [
                    compact_resolved_ingredient(item, include_context=include_context)
                    for item in (resolved_result.get("resolved_ingredients") or [])
                    if isinstance(item, dict)
                ],
            },
            "quality": quality,
            "review": review_payload,
            "ai_input": ai_input,
        }

        if tentative_ai_input is not None:
            result["tentative_ai_input"] = tentative_ai_input

        return clean_empty(result)

    finally:
        if temp_preprocessed_path and temp_preprocessed_path.exists() and not debug:
            try:
                temp_preprocessed_path.unlink()
            except Exception:
                pass


def save_json(
    data: Dict[str, Any],
    output_path: str | Path,
    *,
    compact: bool = False,
    one_ingredient_per_line: bool = False,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if one_ingredient_per_line and "ingredients" in data:
        with output_path.open("w", encoding="utf-8") as f:
            header = {key: value for key, value in data.items() if key != "ingredients"}
            ingredients = data.get("ingredients") or []

            f.write("{")

            first = True
            for key, value in header.items():
                if not first:
                    f.write(",")
                f.write(json.dumps(key, ensure_ascii=False))
                f.write(":")
                f.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")))
                first = False

            if not first:
                f.write(",")
            f.write('"ingredients":[')

            for idx, ingredient in enumerate(ingredients):
                if idx == 0:
                    f.write("\n")
                else:
                    f.write(",\n")
                f.write(json.dumps(ingredient, ensure_ascii=False, separators=(",", ":")))

            if ingredients:
                f.write("\n")

            f.write("]}")
        return

    with output_path.open("w", encoding="utf-8") as f:
        if compact:
            json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
        else:
            json.dump(data, f, ensure_ascii=False, indent=2)


def print_console_summary(result: Dict[str, Any]) -> None:
    quality = result.get("quality") or {}
    ocr = result.get("ocr") or {}
    resolved = (result.get("ingredient_resolution") or {}).get("resolved_ingredients") or []
    ai_input = result.get("ai_input") or result.get("tentative_ai_input") or {}
    ai_counts = ai_input.get("counts") or {}

    if ocr:
        print("\nOCR")
        print("-" * 80)
        print(f"Mejor variante: {ocr.get('best_variant')} | {ocr.get('best_config')}")
        print(f"Score OCR: {ocr.get('score')}")
        print("\nTexto OCR detectado:")
        print("-" * 80)
        print(ocr.get("text") or "[SIN TEXTO]")
        print("-" * 80)

    print("\nIngredientes resueltos")
    print("-" * 80)
    for item in resolved:
        status = "REVISAR" if item.get("needs_review") else "OK"
        name = item.get("canonical_inci") or "None"
        print(
            f"[{status}] {item.get('raw')} -> {name} "
            f"({item.get('match_type')}, {item.get('confidence')})"
        )

    print("\nResumen de calidad")
    print("-" * 80)
    print(f"Parseados: {quality.get('total_parsed')}")
    print(f"Resueltos: {quality.get('total_resolved')}")
    print(f"Revisión: {quality.get('total_needs_review')}")
    print(f"No resueltos: {quality.get('total_unresolved')}")
    print(f"Tasa resolución: {quality.get('resolution_rate')}")
    print(f"Usable para scoring: {quality.get('usable_for_scoring')}")

    print("\nJSON para Gemini")
    print("-" * 80)
    print(f"Ingredientes en ai_input: {ai_counts.get('resolved_ingredients')}")
    print(f"Necesitan revisión: {ai_counts.get('needs_review')}")
    print(f"Sin documento catálogo IA: {ai_counts.get('missing_catalogue_documents')}")

    warnings = quality.get("warnings") or []
    if warnings:
        print("\nAvisos:")
        for warning in warnings:
            print(f"  - {warning}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Pipeline OCR + ingredientes + JSON compacto para Gemini.")
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--image", help="Ruta de imagen recortada o etiqueta completa.")
    input_group.add_argument("--text", help="Texto OCR/lista de ingredientes ya extraída.")

    parser.add_argument("--catalogue", default=str(DEFAULT_CATALOGUE_PATH), help="Ruta a ingredient_catalogue.json.")
    parser.add_argument("--ai-catalogue", default=str(DEFAULT_AI_CATALOGUE_PATH), help="Ruta a ai_ingredient_catalogue.jsonl.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH), help="Ruta del JSON interno de debug.")
    parser.add_argument("--ai-output", default=str(DEFAULT_AI_INPUT_OUTPUT_PATH), help="Ruta del JSON compacto para Gemini.")
    parser.add_argument("--lang", default="eng", help="Idioma Tesseract. Para INCI normalmente eng.")
    parser.add_argument("--tesseract-cmd", default=None, help="Ruta a tesseract.exe si no está en PATH.")
    parser.add_argument("--debug", action="store_true", help="Guarda variantes de preprocesado OCR.")
    parser.add_argument("--psm", type=int, default=None, help="Fuerza un PSM concreto de Tesseract. Ej.: --psm 6")
    parser.add_argument(
        "--with-context",
        action="store_true",
        help="Añade contexto compacto de ingredient_engine al JSON de debug. No es necesario para Gemini.",
    )
    parser.add_argument("--include-ocr-attempts", action="store_true", help="Incluye los mejores intentos OCR en el JSON de debug.")
    parser.add_argument("--no-image-preprocessor", action="store_true", help="Desactiva image_preprocessor.py antes del OCR.")
    parser.add_argument("--review-image-output", default=None, help="Ruta opcional para guardar la imagen resaltada de revisión.")
    parser.add_argument("--pretty-ai-json", action="store_true", help="Guarda ai_input_compact.json con indentación para leerlo mejor.")
    parser.add_argument("--quiet", action="store_true", help="No imprime resumen por consola.")

    args = parser.parse_args()

    try:
        print("Ejecutando analysis_pipeline...")
        result = run_analysis(
            image_path=args.image,
            text=args.text,
            catalogue_path=args.catalogue,
            ai_catalogue_path=args.ai_catalogue,
            lang=args.lang,
            tesseract_cmd=args.tesseract_cmd,
            debug=args.debug,
            psm=args.psm,
            include_context=args.with_context,
            include_ocr_attempts=args.include_ocr_attempts,
            use_image_preprocessor=not args.no_image_preprocessor,
            review_image_output_path=args.review_image_output,
        )

        save_json(result, args.output, compact=False)

        ai_payload = result.get("ai_input") or result.get("tentative_ai_input")
        if ai_payload:
            save_json(
                ai_payload,
                args.ai_output,
                compact=True,
                one_ingredient_per_line=True,
            )

        if not args.quiet:
            print_console_summary(result)

        print(f"\nResultado debug guardado en: {Path(args.output)}")
        if result.get("ai_input"):
            print(f"JSON Gemini guardado en:    {Path(args.ai_output)}")
        elif result.get("tentative_ai_input"):
            print(f"JSON Gemini tentativo guardado en: {Path(args.ai_output)}")
            print("Ojo: el estado es needs_review; no debería llamarse a Gemini hasta confirmar ingredientes.")
        return 0

    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
