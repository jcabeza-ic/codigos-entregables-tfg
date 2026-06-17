"""
ai_scorer.py
-------------
Lee el JSON compacto generado por analysis_pipeline.py y llama a Gemini para obtener
un JSON final de puntuación cosmética.

Entrada recomendada:
    ai_input_compact.json

Uso con Gemini:
    python ai_scorer.py --ai-input ai_input_compact.json

Uso sin gastar API:
    python ai_scorer.py --ai-input ai_input_compact.json --mock

Variables de entorno:
    GEMINI_API_KEY=tu_clave
    GEMINI_MODEL=gemini-2.5-flash

Este script no hace OCR ni resuelve ingredientes. Solo puntúa una lista ya procesada.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_AI_INPUT_JSON = BASE_DIR / "ai_input_compact.json"
DEFAULT_ANALYSIS_JSON = BASE_DIR / "analysis_pipeline_result.json"
DEFAULT_OUTPUT_JSON = BASE_DIR / "ai_score_result.json"
DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


class ScorerError(RuntimeError):
    """Error controlado del scorer."""


REQUIRED_SCORE_KEYS = [
    "overall_score",
    "safety_score",
    "irritation_risk_score",
    "allergen_risk_score",
    "regulatory_risk_score",
    "confidence_score",
    "risk_level",
    "summary",
    "detected_ingredients_count",
    "review_required",
    "ingredient_comments",
    "positive_points",
    "warnings",
    "limitations",
]


SYSTEM_PROMPT = """
Eres un evaluador prudente de fórmulas cosméticas para una aplicación educativa.
Recibirás un JSON con ingredientes INCI detectados por OCR, confianza de resolución y registros reales de CosIng/regulación.

Devuelve exclusivamente un JSON válido, sin markdown, sin texto antes ni después.

Reglas obligatorias:
1. Responde siempre en castellano de España.
2. No diagnostiques enfermedades, no des consejo médico personalizado y no afirmes porcentajes no disponibles.
3. No inventes propiedades toxicológicas, médicas, hormonales, endocrinas, cancerígenas, alergénicas o legales que no aparezcan claramente en los datos recibidos.
4. Si un dato no está explícitamente en cosing_xl o regulatory, no lo afirmes como hecho. Puedes decir "requiere revisión" o "no hay información suficiente".
5. La etiqueta INCI no da concentraciones exactas; solo permite una evaluación orientativa.
6. Si un ingrediente tiene needs_review=true, trátalo como dudoso: no lo uses como confirmación fuerte, reduce confidence_score y añade una advertencia.
7. Si hay suggestions, son alternativas de revisión, no ingredientes confirmados.
8. Usa anexos/regulación con cuidado:
   - Anexo II o regulation_class PROHIBITED implica riesgo regulatorio alto.
   - Anexo III indica uso condicionado/restringido, no prohibición automática.
   - Otros anexos pueden indicar colorantes, conservantes, filtros UV o condiciones concretas según los campos recibidos.
9. No conviertas automáticamente "regulado" en "peligroso". Explica que puede depender de concentración, tipo de producto y condiciones de uso.
10. Comenta solo ingredientes realmente relevantes: prohibidos, restringidos, alérgenos declarables, conservantes relevantes, posibles irritantes, ingredientes positivos destacables o ingredientes dudosos.
11. Las puntuaciones deben ser enteros 0-100.
12. overall_score y safety_score: cuanto más alto, mejor.
13. irritation_risk_score, allergen_risk_score y regulatory_risk_score: cuanto más alto, más riesgo.
14. confidence_score debe reflejar calidad OCR, ingredientes dudosos y cantidad de contexto disponible.
15. Mantén un tono técnico, prudente y no alarmista.
16. El análisis es orientativo, útil para el TFG y para usuario final, pero no es una evaluación clínica definitiva.

Criterios de puntuación:
- Si hay un ingrediente confirmado como prohibido, regulatory_risk_score debe ser alto.
- Si hay ingredientes dudosos por OCR, confidence_score debe bajar de forma clara.
- No pongas overall_score o safety_score extremadamente bajos salvo que haya evidencia regulatoria fuerte y el ingrediente esté confirmado.
- Si hay un ingrediente prohibido pero también varios ingredientes normales, el resumen debe centrarse en el incumplimiento regulatorio sin exagerar riesgos no documentados.

Formato JSON obligatorio:
{
  "overall_score": int,
  "safety_score": int,
  "irritation_risk_score": int,
  "allergen_risk_score": int,
  "regulatory_risk_score": int,
  "confidence_score": int,
  "risk_level": "low" | "medium" | "high" | "unknown",
  "summary": string,
  "detected_ingredients_count": int,
  "review_required": boolean,
  "ingredient_comments": [
    {
      "ingredient": string,
      "severity": "low" | "medium" | "high" | "info",
      "category": "regulatory" | "fragrance_allergen" | "preservative" | "irritation" | "benefit" | "uncertainty" | "other",
      "title": string,
      "comment": string,
      "score_impact": int,
      "evidence": [string]
    }
  ],
  "positive_points": [string],
  "warnings": [string],
  "limitations": [string]
}
""".strip()


USER_PROMPT_TEMPLATE = """
Analiza este producto cosmético usando únicamente los datos del JSON recibido.

Instrucciones importantes:
- No añadas ingredientes que no estén en el JSON.
- No afirmes riesgos que no estén apoyados por los campos recibidos.
- Si un ingrediente está marcado con needs_review=true, considéralo incierto.
- En cada comentario, usa evidence para indicar qué dato concreto justifica la conclusión.
- Si la evidencia no es suficiente, dilo como limitación o incertidumbre.
- Devuelve exclusivamente el JSON final.

JSON de entrada:
{payload_json}
""".strip()

FRAGRANCE_ALLERGENS = {
    "ALPHA-ISOMETHYL IONONE",
    "ALPHA ISOMETHYL IONONE",
    "AMYL CINNAMAL",
    "BENZYL ALCOHOL",
    "BENZYL BENZOATE",
    "BENZYL CINNAMATE",
    "BENZYL SALICYLATE",
    "CINNAMAL",
    "CINNAMYL ALCOHOL",
    "CITRAL",
    "CITRONELLOL",
    "COUMARIN",
    "EUGENOL",
    "EVERNIA PRUNASTRI EXTRACT",
    "EVERNIA FURFURACEA EXTRACT",
    "FARNESOL",
    "GERANIOL",
    "HEXYL CINNAMAL",
    "HYDROXYCITRONELLAL",
    "ISOEUGENOL",
    "LIMONENE",
    "LINALOOL",
}

PRESERVATIVE_HINTS = {
    "BHT",
    "DIAZOLIDINYL UREA",
    "IODOPROPYNYL BUTYLCARBAMATE",
    "METHYLPARABEN",
    "PHENOXYETHANOL",
    "POTASSIUM SORBATE",
    "PROPYLPARABEN",
    "SODIUM BENZOATE",
}

POSITIVE_HINTS = {
    "GLYCERIN": "Contiene glicerina, un humectante muy habitual en cosmética.",
    "PANTHENOL": "Contiene pantenol, usado como acondicionador y humectante cosmético.",
    "NIACINAMIDE": "Contiene niacinamida, ingrediente apreciado en cuidado cosmético de la piel.",
    "SODIUM HYALURONATE": "Contiene sodium hyaluronate, usado como humectante.",
    "TOCOPHEROL": "Contiene tocopherol, empleado como antioxidante cosmético.",
}


# ---------------------------------------------------------------------------
# Utilidades de entrada/salida
# ---------------------------------------------------------------------------

def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def load_dotenv_if_available() -> None:
    try:
        from dotenv import load_dotenv  # type: ignore
    except Exception:
        return
    load_dotenv(BASE_DIR / ".env")


def load_json_any(path: str | Path) -> Any:
    path = Path(path)
    if not path.exists():
        raise ScorerError(f"No existe el archivo JSON: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def clamp_int(value: Any, min_value: int = 0, max_value: int = 100) -> int:
    try:
        number = int(round(float(value)))
    except Exception:
        number = min_value
    return max(min_value, min(max_value, number))


def normalise_simple(value: Any) -> str:
    text = str(value or "").upper().strip()
    text = re.sub(r"[^A-Z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def compact_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


# ---------------------------------------------------------------------------
# Preparación de entrada
# ---------------------------------------------------------------------------

def extract_ai_input(raw: Any) -> Dict[str, Any]:
    """
    Acepta:
    - ai_input_compact.json directamente: {task, counts, ingredients}
    - analysis_pipeline_result.json: { ..., ai_input: {...} }
    """
    if not isinstance(raw, dict):
        raise ScorerError("El JSON de entrada debe ser un objeto/diccionario.")

    if isinstance(raw.get("ai_input"), dict):
        raw = raw["ai_input"]

    if not isinstance(raw.get("ingredients"), list):
        raise ScorerError("No encuentro una lista 'ingredients' en el JSON de entrada.")

    return raw


def get_counts(ai_input: Dict[str, Any]) -> Dict[str, int]:
    counts = ai_input.get("counts") if isinstance(ai_input.get("counts"), dict) else {}
    ingredients = ai_input.get("ingredients") or []

    detected = counts.get("detected_ingredients")
    if detected is None:
        detected = counts.get("detected_ingredients_count")
    if detected is None:
        detected = ai_input.get("detected_ingredients_count")
    if detected is None:
        detected = len(ingredients)

    resolved = counts.get("resolved_ingredients")
    if resolved is None:
        resolved = counts.get("resolved_ingredients_count")
    if resolved is None:
        resolved = ai_input.get("resolved_ingredients_count")
    if resolved is None:
        resolved = len([x for x in ingredients if isinstance(x, dict) and x.get("canonical_inci")])

    needs_review = counts.get("needs_review")
    if needs_review is None:
        needs_review = counts.get("needs_review_count")
    if needs_review is None:
        needs_review = ai_input.get("needs_review_count")
    if needs_review is None:
        needs_review = len([x for x in ingredients if isinstance(x, dict) and x.get("needs_review")])

    unresolved = counts.get("unresolved")
    if unresolved is None:
        unresolved = counts.get("unresolved_count")
    if unresolved is None:
        unresolved = ai_input.get("unresolved_count")
    if unresolved is None:
        unresolved = 0

    return {
        "detected_ingredients": max(0, int(detected or 0)),
        "resolved_ingredients": max(0, int(resolved or 0)),
        "needs_review": max(0, int(needs_review or 0)),
        "unresolved": max(0, int(unresolved or 0)),
    }


def read_validated_names(path: Optional[str | Path]) -> Optional[List[str]]:
    if not path:
        return None
    raw = load_json_any(path)

    if isinstance(raw, list):
        return [str(x) for x in raw]

    if isinstance(raw, dict):
        for key in ["ingredients", "validated_ingredients", "canonical_inci"]:
            if isinstance(raw.get(key), list):
                return [str(x) for x in raw[key]]

    raise ScorerError(
        "validated-json debe ser una lista o un objeto con 'ingredients' / 'validated_ingredients'."
    )


def filter_validated_ingredients(
    ai_input: Dict[str, Any],
    validated_names: Optional[Iterable[str]],
) -> Dict[str, Any]:
    if not validated_names:
        return ai_input

    wanted = {normalise_simple(name) for name in validated_names if str(name).strip()}
    filtered: List[Dict[str, Any]] = []

    for item in ai_input.get("ingredients") or []:
        if not isinstance(item, dict):
            continue
        canonical = item.get("canonical_inci") or item.get("ingredient") or item.get("name")
        if normalise_simple(canonical) in wanted:
            filtered.append(item)

    copied = dict(ai_input)
    copied["ingredients"] = filtered
    copied["counts"] = dict(get_counts(ai_input))
    copied["counts"]["resolved_ingredients"] = len(filtered)
    copied.setdefault("notes", [])
    copied["notes"] = list(copied["notes"]) + [
        "La puntuación se ha realizado usando la lista validada por el usuario."
    ]
    return copied



DROP_KEYS = {
    "text", "evidence_text", "catalogue_document", "catalogue_document_found",
    "source_presence", "derived", "glossary", "id", "source_db", "record_type",
    "source_line", "embedding", "vector", "link", "sccsOpinionUrls",
}


def clean_empty(value: Any) -> Any:
    """Elimina campos vacíos e internos, manteniendo False y 0."""
    if isinstance(value, dict):
        cleaned: Dict[str, Any] = {}
        for key, val in value.items():
            if key in DROP_KEYS:
                continue
            new_val = clean_empty(val)
            if new_val is None or new_val == "" or new_val == [] or new_val == {}:
                continue
            cleaned[str(key)] = new_val
        return cleaned

    if isinstance(value, list):
        items = [clean_empty(item) for item in value]
        return [item for item in items if item is not None and item != "" and item != [] and item != {}]

    return value


def clean_cosing_record(record: Any) -> Dict[str, Any]:
    if not isinstance(record, dict):
        return {}
    return clean_empty(record)


def clean_regulatory_record(record: Any) -> Dict[str, Any]:
    """Convierte registros regulatorios antiguos tipo RAG en datos compactos."""
    if not isinstance(record, dict):
        return {}

    metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else None
    if metadata:
        merged = {
            "source_file": record.get("source_file"),
            "annex": record.get("annex"),
            **metadata,
        }
        return clean_empty(merged)

    return clean_empty(record)


def extract_records_from_ingredient(item: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Soporta tanto el formato nuevo como el antiguo con catalogue_document."""
    cosing_records = item.get("cosing_xl")
    regulatory_records = item.get("regulatory")

    doc = item.get("catalogue_document") if isinstance(item.get("catalogue_document"), dict) else {}
    sources = doc.get("sources") if isinstance(doc.get("sources"), dict) else {}

    if cosing_records is None:
        cosing_records = sources.get("cosing_xl") or []
    if regulatory_records is None:
        regulatory_records = sources.get("regulatory") or []

    if not isinstance(cosing_records, list):
        cosing_records = []
    if not isinstance(regulatory_records, list):
        regulatory_records = []

    clean_cosing = [clean_cosing_record(record) for record in cosing_records]
    clean_regulatory = [clean_regulatory_record(record) for record in regulatory_records]

    clean_cosing = [record for record in clean_cosing if record]
    clean_regulatory = [record for record in clean_regulatory if record]

    return clean_cosing, clean_regulatory


def simplify_ingredient_for_model(item: Any) -> Dict[str, Any]:
    """Deja solo OCR/resolución + registros de CosIng/regulación."""
    if not isinstance(item, dict):
        return {}

    cosing_xl, regulatory = extract_records_from_ingredient(item)

    simplified: Dict[str, Any] = {
        "raw_ocr": item.get("raw_ocr") or item.get("raw"),
        "canonical_inci": item.get("canonical_inci"),
        "confidence": item.get("confidence"),
        "match_type": item.get("match_type"),
        "needs_review": item.get("needs_review"),
    }

    if item.get("cleaned_ocr"):
        simplified["cleaned_ocr"] = item.get("cleaned_ocr")

    suggestions = item.get("suggestions")
    if isinstance(suggestions, list) and suggestions:
        simplified["suggestions"] = [
            clean_empty({
                "canonical_inci": sug.get("canonical_inci"),
                "score": sug.get("score"),
                "has_cosing": sug.get("has_cosing"),
                "has_regulatory": sug.get("has_regulatory"),
            })
            for sug in suggestions[:3]
            if isinstance(sug, dict)
        ]

    if cosing_xl:
        simplified["cosing_xl"] = cosing_xl
    if regulatory:
        simplified["regulatory"] = regulatory

    return clean_empty(simplified)


def simplify_ai_input_for_model(ai_input: Dict[str, Any], max_ingredients: int) -> Tuple[List[Dict[str, Any]], int]:
    ingredients = ai_input.get("ingredients") or []
    if not isinstance(ingredients, list):
        ingredients = []

    limited = ingredients[:max_ingredients]
    omitted = max(len(ingredients) - len(limited), 0)

    simplified = [simplify_ingredient_for_model(item) for item in limited]
    simplified = [item for item in simplified if item]
    return simplified, omitted

def prepare_model_payload(
    ai_input: Dict[str, Any],
    *,
    max_ingredients: int = 80,
    max_input_chars: int = 120_000,
) -> Dict[str, Any]:
    simplified_ingredients, omitted = simplify_ai_input_for_model(ai_input, max_ingredients)

    counts = get_counts(ai_input)
    payload = {
        "task": ai_input.get("task", "cosmetic_product_scoring"),
        "language": "es-ES",
        "counts": {
            **counts,
            "omitted_due_to_limit": omitted,
        },
        "ingredients": simplified_ingredients,
    }

    size = len(compact_json(payload))
    if size > max_input_chars:
        raise ScorerError(
            f"El JSON que se va a mandar a Gemini es demasiado grande ({size} caracteres). "
            "Reduce max_ingredients o compacta más el catálogo."
        )

    return payload


# ---------------------------------------------------------------------------
# Llamada a Gemini
# ---------------------------------------------------------------------------

def parse_json_from_text(text: str) -> Dict[str, Any]:
    text = (text or "").strip()
    if not text:
        raise ScorerError("La IA ha devuelto una respuesta vacía.")

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        first = text.find("{")
        last = text.rfind("}")
        if first == -1 or last == -1 or last <= first:
            raise ScorerError("No se pudo encontrar un objeto JSON en la respuesta de la IA.")
        data = json.loads(text[first:last + 1])

    if not isinstance(data, dict):
        raise ScorerError("La respuesta de la IA no es un objeto JSON.")
    return data


def call_gemini(
    payload: Dict[str, Any],
    *,
    model: str = DEFAULT_MODEL,
    api_key_env: str = "GEMINI_API_KEY",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    load_dotenv_if_available()
    api_key = os.getenv(api_key_env) or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ScorerError(
            f"No encuentro {api_key_env} ni GOOGLE_API_KEY. "
            "Crea un archivo .env con GEMINI_API_KEY=tu_clave."
        )

    try:
        from google import genai  # type: ignore
    except Exception as exc:
        raise ScorerError(
            "Falta instalar google-genai. Ejecuta: pip install google-genai python-dotenv"
        ) from exc

    client = genai.Client(api_key=api_key)
    payload_json = compact_json(payload)    
    full_prompt = (
        SYSTEM_PROMPT
        + "\n\nClaves obligatorias del JSON final: "
        + ", ".join(REQUIRED_SCORE_KEYS)
        + "\n\n"
        + USER_PROMPT_TEMPLATE.format(payload_json=payload_json)
    )

    candidate_models = list(dict.fromkeys([
        model,
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash",
        "gemini-1.5-flash",
    ]))

    errors: List[str] = []

    for candidate_model in candidate_models:
        for attempt in range(1, 4):
            try:
                response = client.models.generate_content(
                    model=candidate_model,
                    contents=full_prompt,
                    config={
                        "response_mime_type": "application/json",
                        "temperature": 0.2,
                    },
                )
                text = getattr(response, "text", "") or ""
                data = parse_json_from_text(text)
                metadata = {
                    "provider": "gemini",
                    "api": "models.generate_content",
                    "model": candidate_model,
                    "attempt": attempt,
                    "response_mime_type": "application/json",
                }
                return normalise_score_result(data, payload), metadata
            except Exception as exc:
                msg = str(exc)
                errors.append(f"{candidate_model} intento {attempt}: {msg}")

                if "503" in msg or "UNAVAILABLE" in msg or "high demand" in msg.lower():
                    time.sleep(2 * attempt)
                    continue
                break

    raise ScorerError("Falló la llamada a Gemini. Últimos errores:\n" + "\n".join(errors[-8:]))


# ---------------------------------------------------------------------------
# Normalización de salida
# ---------------------------------------------------------------------------

def infer_risk_level(overall_score: int) -> str:
    if overall_score >= 75:
        return "low"
    if overall_score >= 50:
        return "medium"
    return "high"


def normalise_score_result(data: Dict[str, Any], payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    result = dict(data)
    counts = get_counts(payload or {}) if payload else {}

    for key in [
        "overall_score",
        "safety_score",
        "irritation_risk_score",
        "allergen_risk_score",
        "regulatory_risk_score",
        "confidence_score",
    ]:
        result[key] = clamp_int(result.get(key), 0, 100)

    if result.get("risk_level") not in {"low", "medium", "high", "unknown"}:
        result["risk_level"] = infer_risk_level(result.get("overall_score", 0))

    detected_default = counts.get("detected_ingredients", 0)
    result["detected_ingredients_count"] = max(
        0,
        int(result.get("detected_ingredients_count") or detected_default or 0),
    )

    if "review_required" not in result:
        result["review_required"] = bool(counts.get("needs_review") or counts.get("unresolved"))
    else:
        result["review_required"] = bool(result.get("review_required"))

    if not isinstance(result.get("summary"), str) or not result["summary"].strip():
        result["summary"] = "Evaluación orientativa generada a partir de los ingredientes detectados."

    for key in ["ingredient_comments", "positive_points", "warnings", "limitations"]:
        if not isinstance(result.get(key), list):
            result[key] = []

    # Limpieza básica de comentarios para que el frontend no reviente si la IA cambia algo.
    clean_comments: List[Dict[str, Any]] = []
    for item in result.get("ingredient_comments") or []:
        if not isinstance(item, dict):
            continue
        clean_comments.append({
            "ingredient": str(item.get("ingredient") or "Ingrediente"),
            "severity": item.get("severity") if item.get("severity") in {"low", "medium", "high", "info"} else "info",
            "category": item.get("category") if item.get("category") in {
                "regulatory", "fragrance_allergen", "preservative", "irritation", "benefit", "uncertainty", "other"
            } else "other",
            "title": str(item.get("title") or "Comentario"),
            "comment": str(item.get("comment") or ""),
            "score_impact": clamp_int(item.get("score_impact"), -30, 20),
            "evidence": item.get("evidence") if isinstance(item.get("evidence"), list) else [],
        })
    result["ingredient_comments"] = clean_comments

    return result


# ---------------------------------------------------------------------------
# Mock local para probar sin API
# ---------------------------------------------------------------------------

def collect_annexes(item: Dict[str, Any]) -> List[str]:
    annexes: List[str] = []

    for record in item.get("cosing_xl") or []:
        if not isinstance(record, dict):
            continue
        for key in ["annexNo", "annex", "annexes", "annex_number"]:
            value = record.get(key)
            if isinstance(value, list):
                annexes.extend(str(x).upper() for x in value)
            elif value:
                annexes.append(str(value).upper())

    for record in item.get("regulatory") or []:
        if not isinstance(record, dict):
            continue
        for key in ["annexNo", "annex", "annexes", "annex_number"]:
            value = record.get(key)
            if isinstance(value, list):
                annexes.extend(str(x).upper() for x in value)
            elif value:
                annexes.append(str(value).upper())

    return list(dict.fromkeys(a.replace("ANEXO", "").replace("ANNEX", "").strip() for a in annexes if a))


def collect_functions(item: Dict[str, Any]) -> List[str]:
    functions: List[str] = []
    for record in item.get("cosing_xl") or []:
        if not isinstance(record, dict):
            continue
        value = record.get("functionName") or record.get("functions")
        if isinstance(value, list):
            functions.extend(str(x) for x in value)
        elif value:
            functions.append(str(value))
    return list(dict.fromkeys(functions))


def mock_score(ai_input: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    ingredients = [x for x in ai_input.get("ingredients") or [] if isinstance(x, dict)]
    counts = get_counts(ai_input)

    comments: List[Dict[str, Any]] = []
    positive_points: List[str] = []
    warnings: List[str] = [
        "Evaluación orientativa: no sustituye el criterio de un profesional.",
        "La etiqueta no indica concentraciones exactas.",
    ]

    allergen_risk = 0
    irritation_risk = 10
    regulatory_risk = 0
    penalty = 0

    for item in ingredients:
        name = str(item.get("canonical_inci") or "").strip().upper()
        norm = normalise_simple(name)
        annexes = collect_annexes(item)
        functions = collect_functions(item)

        if name in POSITIVE_HINTS:
            positive_points.append(POSITIVE_HINTS[name])

        if name in FRAGRANCE_ALLERGENS or norm in {normalise_simple(x) for x in FRAGRANCE_ALLERGENS}:
            allergen_risk += 10
            penalty += 5
            comments.append({
                "ingredient": name,
                "severity": "medium",
                "category": "fragrance_allergen",
                "title": "Alérgeno de fragancia",
                "comment": "Puede ser relevante para personas con sensibilidad a fragancias.",
                "score_impact": -5,
                "evidence": ["Ingrediente perfumante/alérgeno declarable en contexto cosmético."],
            })

        if name in PRESERVATIVE_HINTS:
            irritation_risk += 5
            penalty += 3
            comments.append({
                "ingredient": name,
                "severity": "low",
                "category": "preservative",
                "title": "Conservante o estabilizante relevante",
                "comment": "Conviene destacarlo si el usuario tiene piel muy sensible.",
                "score_impact": -3,
                "evidence": ["Ingrediente usado como conservante/estabilizante o con interés cosmético."],
            })

        if "II" in annexes:
            regulatory_risk += 55
            penalty += 35
            comments.append({
                "ingredient": name,
                "severity": "high",
                "category": "regulatory",
                "title": "Ingrediente con riesgo regulatorio alto",
                "comment": "Aparece asociado a Anexo II, por lo que debe revisarse con especial atención.",
                "score_impact": -30,
                "evidence": ["Anexo II"],
            })
        elif annexes:
            regulatory_risk += 8
            penalty += 3
            comments.append({
                "ingredient": name,
                "severity": "medium",
                "category": "regulatory",
                "title": "Ingrediente con condiciones regulatorias",
                "comment": "Su presencia en anexos no implica prohibición automática; depende de condiciones de uso y concentración.",
                "score_impact": -3,
                "evidence": [f"Anexo(s): {', '.join(annexes[:5])}"] + ([f"Funciones: {', '.join(functions[:4])}"] if functions else []),
            })

        if item.get("needs_review"):
            penalty += 5
            comments.append({
                "ingredient": name or str(item.get("raw_ocr") or "Ingrediente dudoso"),
                "severity": "info",
                "category": "uncertainty",
                "title": "Ingrediente pendiente de revisión",
                "comment": "El OCR o el emparejamiento fuzzy no son completamente seguros. Conviene validarlo antes del scoring final.",
                "score_impact": -5,
                "evidence": [f"raw_ocr: {item.get('raw_ocr')}", f"confidence: {item.get('confidence')}", f"match_type: {item.get('match_type')}"],
            })

    if counts["needs_review"]:
        warnings.append(f"Hay {counts['needs_review']} ingrediente(s) pendientes de revisión manual.")
    if counts["unresolved"]:
        warnings.append(f"Hay {counts['unresolved']} ingrediente(s) no resuelto(s).")

    regulatory_risk = clamp_int(regulatory_risk, 0, 100)
    allergen_risk = clamp_int(allergen_risk, 0, 100)
    irritation_risk = clamp_int(irritation_risk, 0, 100)
    confidence = clamp_int(92 - counts["needs_review"] * 7 - counts["unresolved"] * 15, 20, 100)
    overall = clamp_int(88 - min(penalty, 65) - counts["needs_review"] * 2, 0, 100)
    safety = clamp_int(90 - min(penalty, 65), 0, 100)

    result = {
        "overall_score": overall,
        "safety_score": safety,
        "irritation_risk_score": irritation_risk,
        "allergen_risk_score": allergen_risk,
        "regulatory_risk_score": regulatory_risk,
        "confidence_score": confidence,
        "risk_level": infer_risk_level(overall),
        "summary": "Producto analizado de forma orientativa a partir de los ingredientes detectados. Revisa los ingredientes dudosos antes de considerar el resultado definitivo.",
        "detected_ingredients_count": counts["detected_ingredients"],
        "review_required": bool(counts["needs_review"] or counts["unresolved"]),
        "ingredient_comments": comments[:20],
        "positive_points": list(dict.fromkeys(positive_points))[:8],
        "warnings": warnings,
        "limitations": [
            "No se conocen las concentraciones exactas.",
            "El orden INCI aporta información aproximada, pero no porcentajes.",
            "El resultado depende de la calidad del OCR y de la validación del usuario.",
        ],
    }
    return result, {"provider": "mock", "api": "local_heuristic", "model": "none"}


# ---------------------------------------------------------------------------
# API interna para backend
# ---------------------------------------------------------------------------

def score_from_ai_input(
    ai_input: Dict[str, Any],
    *,
    model: str = DEFAULT_MODEL,
    mock: bool = False,
    validated_names: Optional[Iterable[str]] = None,
    max_ingredients: int = 80,
    max_input_chars: int = 120_000,
) -> Dict[str, Any]:
    ai_input = extract_ai_input(ai_input)
    ai_input = filter_validated_ingredients(ai_input, validated_names)
    payload = prepare_model_payload(
        ai_input,
        max_ingredients=max_ingredients,
        max_input_chars=max_input_chars,
    )

    if mock:
        score_result, metadata = mock_score(payload)
    else:
        score_result, metadata = call_gemini(payload, model=model)

    counts = get_counts(ai_input)
    return {
        "status": "ok",
        "created_at": now_iso(),
        "scorer": metadata,
        "input_summary": {
            **counts,
            "ingredients_sent_to_model": len(payload.get("ingredients") or []),
            "input_chars_sent_to_model": len(compact_json(payload)),
        },
        "score": normalise_score_result(score_result, payload),
    }


def print_console_summary(result: Dict[str, Any]) -> None:
    score = result.get("score") or {}
    print("\nResultado scoring")
    print("-" * 80)
    print(f"Overall: {score.get('overall_score')} / 100")
    print(f"Safety: {score.get('safety_score')} / 100")
    print(f"Riesgo irritación: {score.get('irritation_risk_score')} / 100")
    print(f"Riesgo alérgenos: {score.get('allergen_risk_score')} / 100")
    print(f"Riesgo regulatorio: {score.get('regulatory_risk_score')} / 100")
    print(f"Confianza: {score.get('confidence_score')} / 100")
    print(f"Nivel: {score.get('risk_level')}")
    print(f"Resumen: {score.get('summary')}")

    comments = score.get("ingredient_comments") or []
    print(f"\nComentarios por ingrediente: {len(comments)}")
    for item in comments[:8]:
        print(f"  - {item.get('ingredient')}: {item.get('title')} ({item.get('severity')})")

    warnings = score.get("warnings") or []
    if warnings:
        print("\nAvisos:")
        for warning in warnings:
            print(f"  - {warning}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Scoring IA para análisis cosmético del TFG.")
    parser.add_argument(
        "--ai-input",
        default=str(DEFAULT_AI_INPUT_JSON),
        help="Ruta al JSON compacto generado por analysis_pipeline.py. Recomendado: ai_input_compact.json",
    )
    parser.add_argument(
        "--analysis-json",
        default=None,
        help="Compatibilidad antigua: ruta a analysis_pipeline_result.json. Si se usa, se extrae ai_input.",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_JSON),
        help="Ruta donde guardar el JSON final de scoring.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Modelo de Gemini. También puede definirse con GEMINI_MODEL.",
    )
    parser.add_argument("--mock", action="store_true", help="No llama a Gemini; genera salida local de prueba.")
    parser.add_argument(
        "--validated-json",
        default=None,
        help="Opcional: JSON con lista de INCI validados por el usuario.",
    )
    parser.add_argument("--max-ingredients", type=int, default=80, help="Máximo de ingredientes enviados a Gemini.")
    parser.add_argument(
        "--max-input-chars",
        type=int,
        default=120_000,
        help="Límite de caracteres del payload compacto que se mandará a Gemini.",
    )
    parser.add_argument("--quiet", action="store_true", help="No imprime resumen por consola.")

    args = parser.parse_args()

    try:
        print("Ejecutando ai_scorer...")

        input_path = args.analysis_json or args.ai_input
        raw_input = load_json_any(input_path)
        ai_input = extract_ai_input(raw_input)
        validated_names = read_validated_names(args.validated_json)

        result = score_from_ai_input(
            ai_input,
            model=args.model,
            mock=args.mock,
            validated_names=validated_names,
            max_ingredients=args.max_ingredients,
            max_input_chars=args.max_input_chars,
        )

        save_json(result, args.output)

        if not args.quiet:
            print_console_summary(result)

        print(f"\nResultado guardado en: {Path(args.output).resolve()}")
        return 0

    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
