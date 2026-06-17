"""
product_cache_db.py
===================

Capa local para búsqueda y caché de productos cosméticos por código de barras.

Objetivo dentro del TFG:
- Buscar primero en una BD local SQLite.
- Si no existe, consultar Open Beauty Facts por código de barras.
- Extraer nombre, marca, imagen e ingredientes.
- Guardar el resultado en SQLite para acelerar futuras consultas.
- Permitir guardar productos resueltos por OCR cuando Open Beauty Facts no tenga datos.

No guarda respuestas de Gemini ni scoring de IA.

Uso típico desde backend_api.py:

    from product_cache_db import lookup_product_by_barcode, save_ocr_product

    result = lookup_product_by_barcode("8402001017209")
    if result["status"] == "found":
        ingredients = result["ingredients"]
    else:
        # continuar con flujo OCR

    save_ocr_product(
        barcode="8402001017209",
        ingredients=["AQUA", "GLYCERIN"],
        ingredients_text="Aqua, Glycerin",
    )
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


# -----------------------------------------------------------------------------
# Configuración
# -----------------------------------------------------------------------------

MODULE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = MODULE_DIR / "data" / "products_cache.sqlite"

OPEN_BEAUTY_BASE_URL = "https://world.openbeautyfacts.org"

# Open Beauty/Open Food Facts pide que las apps se identifiquen con User-Agent.
# Cambia el contacto por el tuyo si quieres dejarlo más fino para la memoria.
DEFAULT_USER_AGENT = "CosmeticAnalyzerTFG/1.0 (local TFG project; contact: student@example.com)"

# Campos que nos interesan. Pedir menos campos reduce tiempo y tamaño de respuesta.
OPEN_BEAUTY_FIELDS = [
    "code",
    "product_name",
    "product_name_es",
    "product_name_en",
    "generic_name",
    "generic_name_es",
    "brands",
    "ingredients_text",
    "ingredients_text_es",
    "ingredients_text_en",
    "ingredients",
    "ingredients_tags",
    "image_url",
    "image_front_url",
    "image_ingredients_url",
]


# -----------------------------------------------------------------------------
# Utilidades generales
# -----------------------------------------------------------------------------

def now_iso() -> str:
    """Devuelve timestamp UTC ISO-8601."""
    return datetime.now(timezone.utc).isoformat()


def clean_barcode(barcode: str) -> str:
    """Normaliza un código de barras dejando solo dígitos."""
    if barcode is None:
        return ""
    return re.sub(r"\D+", "", str(barcode).strip())


def validate_barcode(barcode: str) -> str:
    """
    Valida formato básico de código de barras.

    No fuerza EAN-13 únicamente porque algunos cosméticos pueden usar EAN-8,
    UPC-A u otros formatos numéricos.
    """
    code = clean_barcode(barcode)
    if not code:
        raise ValueError("El código de barras está vacío.")
    if len(code) < 6 or len(code) > 32:
        raise ValueError(f"Código de barras inválido: {barcode!r}")
    return code


def safe_json_loads(value: Optional[str], default: Any = None) -> Any:
    if not value:
        return default
    try:
        return json.loads(value)
    except Exception:
        return default


def json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def normalise_space(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


# -----------------------------------------------------------------------------
# SQLite
# -----------------------------------------------------------------------------

def get_connection(db_path: Path | str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def init_product_cache(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Crea la BD y tablas si no existen."""
    with get_connection(db_path) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS products (
                barcode TEXT PRIMARY KEY,
                product_name TEXT,
                brands TEXT,
                source TEXT NOT NULL,
                source_url TEXT,
                image_url TEXT,
                ingredients_text TEXT,
                ingredients_json TEXT NOT NULL DEFAULT '[]',
                canonical_ingredients_json TEXT,
                metadata_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_products_source
            ON products(source);
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS product_lookup_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                barcode TEXT NOT NULL,
                event TEXT NOT NULL,
                source TEXT,
                message TEXT,
                created_at TEXT NOT NULL
            );
            """
        )
        conn.commit()


def log_lookup_event(
    barcode: str,
    event: str,
    source: Optional[str] = None,
    message: Optional[str] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Guarda un evento de diagnóstico. Nunca debe romper el flujo principal."""
    try:
        init_product_cache(db_path)
        with get_connection(db_path) as conn:
            conn.execute(
                """
                INSERT INTO product_lookup_log(barcode, event, source, message, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (clean_barcode(barcode), event, source, message, now_iso()),
            )
            conn.commit()
    except Exception:
        pass


def row_to_product(row: sqlite3.Row) -> Dict[str, Any]:
    ingredients = safe_json_loads(row["ingredients_json"], []) or []
    canonical_ingredients = safe_json_loads(row["canonical_ingredients_json"], None)
    metadata = safe_json_loads(row["metadata_json"], {}) or {}

    return {
        "status": "found",
        "source": row["source"],
        "cached": True,
        "barcode": row["barcode"],
        "product_name": row["product_name"],
        "brands": row["brands"],
        "image_url": row["image_url"],
        "ingredients_text": row["ingredients_text"],
        "ingredients": ingredients,
        "canonical_ingredients": canonical_ingredients,
        "metadata": metadata,
        "source_url": row["source_url"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "needs_ocr": False,
    }


def get_cached_product(
    barcode: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> Optional[Dict[str, Any]]:
    """Busca un producto en SQLite por código de barras."""
    code = validate_barcode(barcode)
    init_product_cache(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM products WHERE barcode = ?",
            (code,),
        ).fetchone()
    return row_to_product(row) if row else None


def upsert_product(
    *,
    barcode: str,
    source: str,
    product_name: Optional[str] = None,
    brands: Optional[str] = None,
    source_url: Optional[str] = None,
    image_url: Optional[str] = None,
    ingredients_text: Optional[str] = None,
    ingredients: Optional[Iterable[str]] = None,
    canonical_ingredients: Optional[Iterable[Any]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """
    Inserta o actualiza un producto en la caché.

    `ingredients` debería ser la lista cruda extraída de Open Beauty Facts o OCR.
    `canonical_ingredients` puede ser la lista final tras resolver con tu ingredient_engine.
    """
    code = validate_barcode(barcode)
    init_product_cache(db_path)

    ingredient_list = [normalise_space(str(x)) for x in (ingredients or []) if normalise_space(str(x))]
    canonical_list = None
    if canonical_ingredients is not None:
        canonical_list = list(canonical_ingredients)

    ts = now_iso()
    with get_connection(db_path) as conn:
        old = conn.execute(
            "SELECT created_at FROM products WHERE barcode = ?",
            (code,),
        ).fetchone()
        created_at = old["created_at"] if old else ts

        conn.execute(
            """
            INSERT INTO products(
                barcode,
                product_name,
                brands,
                source,
                source_url,
                image_url,
                ingredients_text,
                ingredients_json,
                canonical_ingredients_json,
                metadata_json,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(barcode) DO UPDATE SET
                product_name = excluded.product_name,
                brands = excluded.brands,
                source = excluded.source,
                source_url = excluded.source_url,
                image_url = excluded.image_url,
                ingredients_text = excluded.ingredients_text,
                ingredients_json = excluded.ingredients_json,
                canonical_ingredients_json = excluded.canonical_ingredients_json,
                metadata_json = excluded.metadata_json,
                updated_at = excluded.updated_at
            """,
            (
                code,
                product_name,
                brands,
                source,
                source_url,
                image_url,
                ingredients_text,
                json_dumps(ingredient_list),
                json_dumps(canonical_list) if canonical_list is not None else None,
                json_dumps(metadata or {}),
                created_at,
                ts,
            ),
        )
        conn.commit()

    saved = get_cached_product(code, db_path=db_path)
    assert saved is not None
    return saved


def save_ocr_product(
    *,
    barcode: str,
    ingredients: Iterable[str],
    ingredients_text: Optional[str] = None,
    canonical_ingredients: Optional[Iterable[Any]] = None,
    product_name: Optional[str] = None,
    brands: Optional[str] = None,
    image_url: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """
    Guarda en la BD un producto cuyos ingredientes han salido del flujo OCR.

    Esta función es la que llamaremos al terminar `/analyze` + `/confirm-ingredient`
    cuando el producto venía de un código de barras no encontrado en Open Beauty Facts.
    """
    ingredient_list = [normalise_space(str(x)) for x in ingredients if normalise_space(str(x))]
    if not ingredients_text:
        ingredients_text = ", ".join(ingredient_list)

    result = upsert_product(
        barcode=barcode,
        source="user_ocr",
        product_name=product_name,
        brands=brands,
        source_url=None,
        image_url=image_url,
        ingredients_text=ingredients_text,
        ingredients=ingredient_list,
        canonical_ingredients=canonical_ingredients,
        metadata={**(metadata or {}), "saved_from": "ocr_flow"},
        db_path=db_path,
    )
    log_lookup_event(barcode, "saved_from_ocr", "user_ocr", db_path=db_path)
    return result


# -----------------------------------------------------------------------------
# Open Beauty Facts
# -----------------------------------------------------------------------------

def build_openbeauty_url(barcode: str) -> str:
    code = validate_barcode(barcode)
    params = urlencode({"fields": ",".join(OPEN_BEAUTY_FIELDS)})
    return f"{OPEN_BEAUTY_BASE_URL}/api/v0/product/{code}.json?{params}"


def http_get_json(url: str, *, timeout: float = 8.0, user_agent: str = DEFAULT_USER_AGENT) -> Dict[str, Any]:
    req = Request(
        url,
        headers={
            "User-Agent": user_agent,
            "Accept": "application/json",
        },
        method="GET",
    )
    with urlopen(req, timeout=timeout) as response:
        charset = response.headers.get_content_charset() or "utf-8"
        payload = response.read().decode(charset, errors="replace")
    return json.loads(payload)


def fetch_openbeauty_product(
    barcode: str,
    *,
    timeout: float = 8.0,
    user_agent: str = DEFAULT_USER_AGENT,
) -> Dict[str, Any]:
    """
    Consulta Open Beauty Facts por código de barras y devuelve una respuesta normalizada.

    No guarda en BD. Para el flujo completo usa `lookup_product_by_barcode`.
    """
    code = validate_barcode(barcode)
    url = build_openbeauty_url(code)

    started = time.perf_counter()
    try:
        data = http_get_json(url, timeout=timeout, user_agent=user_agent)
    except HTTPError as exc:
        return {
            "status": "external_error",
            "barcode": code,
            "source": "openbeautyfacts",
            "needs_ocr": True,
            "error": f"HTTP {exc.code}",
            "message": f"Open Beauty Facts devolvió HTTP {exc.code}.",
            "source_url": url,
        }
    except URLError as exc:
        return {
            "status": "external_error",
            "barcode": code,
            "source": "openbeautyfacts",
            "needs_ocr": True,
            "error": str(exc.reason),
            "message": "No se pudo conectar con Open Beauty Facts.",
            "source_url": url,
        }
    except Exception as exc:
        return {
            "status": "external_error",
            "barcode": code,
            "source": "openbeautyfacts",
            "needs_ocr": True,
            "error": repr(exc),
            "message": "Error consultando Open Beauty Facts.",
            "source_url": url,
        }

    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    api_status = data.get("status")
    product = data.get("product") or {}

    if int(api_status or 0) != 1 or not product:
        return {
            "status": "not_found",
            "barcode": code,
            "source": "openbeautyfacts",
            "needs_ocr": True,
            "message": "Producto no encontrado en Open Beauty Facts.",
            "source_url": url,
            "api_status": api_status,
            "api_status_verbose": data.get("status_verbose"),
            "elapsed_ms": elapsed_ms,
        }

    normalized = normalize_openbeauty_product(code, product, source_url=url)
    normalized["elapsed_ms"] = elapsed_ms
    return normalized


def normalize_openbeauty_product(
    barcode: str,
    product: Dict[str, Any],
    *,
    source_url: Optional[str] = None,
) -> Dict[str, Any]:
    """Convierte el producto de Open Beauty Facts a nuestra estructura pública."""
    code = validate_barcode(barcode)

    product_name = first_non_empty(
        product.get("product_name_es"),
        product.get("product_name"),
        product.get("product_name_en"),
        product.get("generic_name_es"),
        product.get("generic_name"),
    )
    brands = first_non_empty(product.get("brands"))

    ingredients_text = first_non_empty(
        product.get("ingredients_text_es"),
        product.get("ingredients_text"),
        product.get("ingredients_text_en"),
        product.get("ingredients_text_fr"),
    )

    ingredients = extract_ingredients(product, ingredients_text=ingredients_text)
    image_url = best_image_url(product)

    has_ingredients = bool(ingredients) or bool(ingredients_text)
    if not has_ingredients:
        return {
            "status": "not_found",
            "barcode": code,
            "source": "openbeautyfacts",
            "needs_ocr": True,
            "message": "Producto encontrado en Open Beauty Facts, pero sin lista de ingredientes utilizable.",
            "source_url": source_url,
            "product_name": product_name,
            "brands": brands,
            "image_url": image_url,
        }

    return {
        "status": "found",
        "source": "openbeautyfacts",
        "cached": False,
        "barcode": code,
        "product_name": product_name,
        "brands": brands,
        "image_url": image_url,
        "ingredients_text": ingredients_text or ", ".join(ingredients),
        "ingredients": ingredients,
        "canonical_ingredients": None,
        "metadata": {
            "categories": product.get("categories"),
            "countries": product.get("countries"),
            "last_modified_t": product.get("last_modified_t"),
            "ingredients_tags": product.get("ingredients_tags") or [],
        },
        "source_url": source_url,
        "needs_ocr": False,
    }


def lookup_product_by_barcode(
    barcode: str,
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
    force_refresh: bool = False,
    timeout: float = 8.0,
    user_agent: str = DEFAULT_USER_AGENT,
) -> Dict[str, Any]:
    """
    Flujo completo de búsqueda por código de barras.

    1. Busca en SQLite.
    2. Si no está o `force_refresh=True`, consulta Open Beauty Facts.
    3. Si Open Beauty devuelve ingredientes, guarda en SQLite.
    4. Si no, devuelve `needs_ocr=True`.
    """
    code = validate_barcode(barcode)
    init_product_cache(db_path)

    if not force_refresh:
        cached = get_cached_product(code, db_path=db_path)
        if cached and (cached.get("ingredients") or cached.get("ingredients_text")):
            log_lookup_event(code, "cache_hit", cached.get("source"), db_path=db_path)
            return cached

    log_lookup_event(code, "cache_miss", "local_db", db_path=db_path)
    external = fetch_openbeauty_product(code, timeout=timeout, user_agent=user_agent)

    if external.get("status") == "found":
        saved = upsert_product(
            barcode=code,
            source="openbeautyfacts",
            product_name=external.get("product_name"),
            brands=external.get("brands"),
            source_url=external.get("source_url"),
            image_url=external.get("image_url"),
            ingredients_text=external.get("ingredients_text"),
            ingredients=external.get("ingredients") or [],
            canonical_ingredients=external.get("canonical_ingredients"),
            metadata=external.get("metadata") or {},
            db_path=db_path,
        )
        saved["cached"] = False
        saved["message"] = "Producto encontrado en Open Beauty Facts y guardado en caché local."
        log_lookup_event(code, "external_found", "openbeautyfacts", db_path=db_path)
        return saved

    # Si falla la API pero había caché antigua, se puede devolver como fallback.
    cached = get_cached_product(code, db_path=db_path)
    if cached and (cached.get("ingredients") or cached.get("ingredients_text")):
        cached["warning"] = "No se pudo refrescar Open Beauty Facts; se usa caché local."
        cached["external_status"] = external.get("status")
        cached["external_error"] = external.get("error")
        log_lookup_event(code, "external_failed_cache_fallback", "local_db", external.get("error"), db_path=db_path)
        return cached

    log_lookup_event(
        code,
        external.get("status", "external_not_found"),
        "openbeautyfacts",
        external.get("message") or external.get("error"),
        db_path=db_path,
    )
    return external


# -----------------------------------------------------------------------------
# Extracción de ingredientes / imagen
# -----------------------------------------------------------------------------

def first_non_empty(*values: Any) -> Optional[str]:
    for value in values:
        if value is None:
            continue
        if isinstance(value, list):
            value = ", ".join(str(v) for v in value if str(v).strip())
        value = normalise_space(str(value))
        if value:
            return value
    return None


def extract_ingredients(product: Dict[str, Any], *, ingredients_text: Optional[str] = None) -> List[str]:
    """
    Extrae ingredientes desde el JSON de Open Beauty Facts.

    Prioridad:
    1. ingredients_text si está disponible, porque conserva la lista de etiqueta.
    2. product.ingredients si la API lo trae estructurado.
    3. ingredients_tags como último recurso, limpiando prefijos de taxonomía.
    """
    if ingredients_text:
        parsed = split_ingredients_text(ingredients_text)
        if parsed:
            return parsed

    structured = product.get("ingredients")
    if isinstance(structured, list):
        out: List[str] = []
        for item in structured:
            if not isinstance(item, dict):
                continue
            text = first_non_empty(
                item.get("text_es"),
                item.get("text"),
                item.get("id"),
            )
            if text:
                text = clean_taxonomy_ingredient(text)
                if text:
                    out.append(text)
        out = dedupe_preserve_order(out)
        if out:
            return out

    tags = product.get("ingredients_tags")
    if isinstance(tags, list):
        out = [clean_taxonomy_ingredient(str(tag)) for tag in tags]
        out = [x for x in out if x]
        return dedupe_preserve_order(out)

    return []


def split_ingredients_text(text: str) -> List[str]:
    """
    Parte una lista de ingredientes evitando separar comas dentro de paréntesis.

    Ejemplo:
    "Aqua, Acrylates/C10-30 Alkyl Acrylate Crosspolymer, Parfum (Fragrance)"
    """
    if not text:
        return []

    text = normalise_space(text)
    text = re.sub(
        r"^(ingredients|ingredientes|ingrédients|inci|composition)\s*[:\-]\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = text.replace("•", ",").replace(";", ",")

    parts: List[str] = []
    current: List[str] = []
    depth = 0

    for char in text:
        if char in "([{" :
            depth += 1
        elif char in ")]}" and depth > 0:
            depth -= 1

        if char == "," and depth == 0:
            part = clean_ingredient_piece("".join(current))
            if part:
                parts.append(part)
            current = []
        else:
            current.append(char)

    last = clean_ingredient_piece("".join(current))
    if last:
        parts.append(last)

    return dedupe_preserve_order(parts)


def clean_ingredient_piece(value: str) -> str:
    value = normalise_space(value)
    value = value.strip(" .,:;|/\\")
    value = re.sub(r"^[*\-–—]+\s*", "", value)
    value = re.sub(r"\s*\(\s*may contain.*$", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\s*\[\s*may contain.*$", "", value, flags=re.IGNORECASE)
    value = normalise_space(value)
    return value


def clean_taxonomy_ingredient(value: str) -> str:
    value = normalise_space(value)
    value = re.sub(r"^[a-z]{2}:", "", value, flags=re.IGNORECASE)
    value = value.replace("-", " ")
    value = normalise_space(value)
    return value


def dedupe_preserve_order(values: Iterable[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for value in values:
        key = normalise_space(value).casefold()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(normalise_space(value))
    return out


def best_image_url(product: Dict[str, Any]) -> Optional[str]:
    """Escoge la mejor URL de imagen disponible en el JSON de Open Beauty Facts."""
    direct = first_non_empty(
        product.get("image_ingredients_url"),
        product.get("image_front_url"),
        product.get("image_url"),
    )
    if direct:
        return direct

    selected = product.get("selected_images")
    if isinstance(selected, dict):
        # Intentamos primero ingredientes, luego frontal.
        for kind in ("ingredients", "front"):
            block = selected.get(kind)
            url = extract_selected_image_url(block)
            if url:
                return url
    return None


def extract_selected_image_url(block: Any) -> Optional[str]:
    """Extrae URL de selected_images si viene en formato nested."""
    if not isinstance(block, dict):
        return None

    # Formatos habituales: display/es, display/en, small/es, thumb/es...
    for size in ("display", "small", "thumb"):
        size_block = block.get(size)
        if isinstance(size_block, dict):
            for lang in ("es", "en", "fr", "xx"):
                url = first_non_empty(size_block.get(lang))
                if url:
                    return url
            for value in size_block.values():
                url = first_non_empty(value)
                if url:
                    return url
    return None


# -----------------------------------------------------------------------------
# Respuestas auxiliares para FastAPI
# -----------------------------------------------------------------------------

def needs_ocr_response(barcode: str, message: Optional[str] = None) -> Dict[str, Any]:
    """Respuesta estándar para indicar al frontend que debe pasar al flujo de foto/OCR."""
    code = validate_barcode(barcode)
    return {
        "status": "needs_ocr",
        "barcode": code,
        "needs_ocr": True,
        "message": message or "No se han encontrado ingredientes por código de barras. Continúa con foto/OCR.",
        "next_step": "analyze_image",
    }


def public_product_response(product: Dict[str, Any]) -> Dict[str, Any]:
    """
    Limpia una respuesta de producto para enviarla al frontend.

    Mantiene solo campos útiles y evita exponer detalles internos de SQLite.
    """
    status = product.get("status")
    if status != "found":
        return product

    return {
        "status": "found",
        "source": product.get("source"),
        "cached": bool(product.get("cached")),
        "barcode": product.get("barcode"),
        "product": {
            "product_name": product.get("product_name"),
            "brands": product.get("brands"),
            "image_url": product.get("image_url"),
        },
        "ingredients_text": product.get("ingredients_text"),
        "ingredients": product.get("ingredients") or [],
        "canonical_ingredients": product.get("canonical_ingredients"),
        "needs_ocr": False,
        "message": product.get("message"),
    }


# -----------------------------------------------------------------------------
# Prueba manual rápida: python product_cache_db.py 8402001017209
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    test_code = sys.argv[1] if len(sys.argv) > 1 else "8402001017209"
    result = lookup_product_by_barcode(test_code)
    print(json.dumps(public_product_response(result), ensure_ascii=False, indent=2))
