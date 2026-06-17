"""
ocr_engine.py
-------------
Módulo sencillo de OCR local para el pipeline del TFG.

Uso básico:
    python ocr_engine.py --image etiqueta.jpg

Uso con extracción de nombres buenos, si ingredient_engine.py está en la misma carpeta:
    python ocr_engine.py --image etiqueta.jpg --resolve

Requisitos Python:
    pip install pytesseract pillow opencv-python

Además, en Windows debes tener instalado Tesseract OCR como programa del sistema.
Ruta habitual:
    C:\\Program Files\\Tesseract-OCR\\tesseract.exe

Si no está en el PATH, este script intenta usar esa ruta por defecto.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

try:
    from PIL import Image
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("Falta Pillow. Instala con: pip install pillow") from exc

try:
    import pytesseract
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("Falta pytesseract. Instala con: pip install pytesseract") from exc


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_TESSERACT_CMD = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
DEFAULT_OUTPUT_JSON = BASE_DIR / "ocr_result.json"
DEFAULT_DEBUG_DIR = BASE_DIR / "ocr_debug"

# Para etiquetas de ingredientes suele funcionar mejor tratar la imagen como un bloque de texto.
# psm 6 = bloque uniforme de texto
# psm 11 = texto disperso
DEFAULT_TESSERACT_CONFIGS = [
    "--oem 3 --psm 6",
    "--oem 3 --psm 11",
]


def configure_tesseract(tesseract_cmd: Optional[str] = None) -> None:
    """Configura la ruta de Tesseract en Windows si no está en PATH."""
    if tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
        return

    if os.name == "nt" and Path(DEFAULT_TESSERACT_CMD).exists():
        pytesseract.pytesseract.tesseract_cmd = DEFAULT_TESSERACT_CMD


def check_tesseract_available() -> str:
    """Comprueba que Tesseract responde y devuelve la versión."""
    try:
        return str(pytesseract.get_tesseract_version())
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "No se ha podido ejecutar Tesseract. "
            "Instala Tesseract OCR y/o configura la ruta con --tesseract-cmd."
        ) from exc


def load_image_cv(image_path: Path):
    """Carga imagen con OpenCV."""
    if cv2 is None:
        raise RuntimeError("Falta OpenCV. Instala con: pip install opencv-python")

    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {image_path}")
    return image


def resize_if_small(gray, target_width: int = 1600):
    """Aumenta tamaño si la imagen es pequeña. Tesseract suele mejorar con texto más grande."""
    height, width = gray.shape[:2]
    if width >= target_width:
        return gray
    scale = target_width / max(width, 1)
    new_size = (target_width, int(height * scale))
    return cv2.resize(gray, new_size, interpolation=cv2.INTER_CUBIC)


def preprocess_variants(image_path: Path, debug_dir: Optional[Path] = None) -> List[Tuple[str, Any]]:
    """
    Genera varias versiones preprocesadas de la imagen.

    Devolvemos varias porque con fotos reales no siempre gana el mismo preprocesado.
    Luego elegimos el texto que parezca más útil.
    """
    image = load_image_cv(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = resize_if_small(gray)

    variants: List[Tuple[str, Any]] = []
    variants.append(("gray", gray))

    # Ligero suavizado para reducir ruido.
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    variants.append(("blur", blur))

    # Umbral Otsu: útil en etiquetas con buen contraste.
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants.append(("otsu", otsu))

    # Umbral adaptativo: útil con iluminación irregular.
    adaptive = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )
    variants.append(("adaptive", adaptive))

    # Aumentar contraste local.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contrast = clahe.apply(gray)
    variants.append(("contrast", contrast))

    # Enfoque suave.
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharpened = cv2.filter2D(gray, -1, kernel)
    variants.append(("sharpened", sharpened))

    if debug_dir:
        debug_dir.mkdir(parents=True, exist_ok=True)
        for name, variant in variants:
            cv2.imwrite(str(debug_dir / f"{name}.png"), variant)

    return variants


def clean_ocr_text(text: str) -> str:
    """Limpieza suave del texto OCR, sin tocar demasiado para no perder ingredientes."""
    text = text.replace("\r", "\n")
    text = re.sub(r"[\t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ ]{2,}", " ", text)
    return text.strip()


def text_quality_score(text: str) -> float:
    """
    Heurística simple para elegir el mejor OCR entre varias versiones.
    Premia textos largos, con comas y palabras típicas de etiquetas INCI.
    Penaliza basura con demasiados símbolos raros.
    """
    if not text:
        return 0.0

    cleaned = clean_ocr_text(text)
    letters = len(re.findall(r"[A-Za-z]", cleaned))
    digits = len(re.findall(r"\d", cleaned))
    commas = cleaned.count(",")
    useful_words = len(
        re.findall(
            r"\b(ingredients?|aqua|water|glycerin|parfum|extract|oil|acid|glycol|sodium|ci)\b",
            cleaned,
            flags=re.IGNORECASE,
        )
    )
    weird = len(re.findall(r"[^A-Za-z0-9,.;:/+\-()\[\]\s]", cleaned))

    return letters + 0.5 * digits + 5 * commas + 20 * useful_words - 3 * weird


def run_tesseract_on_image(image, lang: str = "eng", config: str = "--oem 3 --psm 6") -> str:
    """Ejecuta Tesseract sobre una imagen ya cargada/preprocesada."""
    return pytesseract.image_to_string(image, lang=lang, config=config)


def extract_text_from_image(
    image_path: str | Path,
    lang: str = "eng",
    tesseract_cmd: Optional[str] = None,
    debug: bool = False,
) -> Dict[str, Any]:
    """
    Extrae texto de una imagen con varias estrategias y devuelve la mejor salida.
    """
    configure_tesseract(tesseract_cmd)
    version = check_tesseract_available()

    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"No existe la imagen: {image_path}")

    debug_dir = DEFAULT_DEBUG_DIR if debug else None
    variants = preprocess_variants(image_path, debug_dir=debug_dir)

    attempts: List[Dict[str, Any]] = []

    for variant_name, variant_image in variants:
        for config in DEFAULT_TESSERACT_CONFIGS:
            raw_text = run_tesseract_on_image(variant_image, lang=lang, config=config)
            cleaned_text = clean_ocr_text(raw_text)
            attempts.append(
                {
                    "variant": variant_name,
                    "config": config,
                    "text": cleaned_text,
                    "score": text_quality_score(cleaned_text),
                }
            )

    best = max(attempts, key=lambda item: item["score"]) if attempts else {
        "variant": None,
        "config": None,
        "text": "",
        "score": 0.0,
    }

    return {
        "image_path": str(image_path),
        "tesseract_version": version,
        "best_variant": best["variant"],
        "best_config": best["config"],
        "text": best["text"],
        "score": best["score"],
        "attempts": attempts,
        "debug_dir": str(debug_dir) if debug_dir else None,
    }


def resolve_ocr_text_if_possible(ocr_text: str, with_context: bool = False):
    try:
        from ingredient_engine import load_catalogue, resolve_ocr_text
    except Exception as exc:
        print(f"No se pudo importar ingredient_engine.py: {exc}")
        return None

    catalogue_path = BASE_DIR / "ingredient_catalogue.json"
    if not catalogue_path.exists():
        print(f"No existe el catálogo en: {catalogue_path}")
        return None

    catalogue = load_catalogue(catalogue_path)
    return resolve_ocr_text(
        ocr_text,
        catalogue,
        include_context=with_context,
    )

def save_json(data: Dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def main() -> int:
    parser = argparse.ArgumentParser(description="OCR local para etiquetas de ingredientes cosméticos.")
    parser.add_argument("--image", required=True, help="Ruta de la imagen de la etiqueta.")
    parser.add_argument("--lang", default="eng", help="Idioma Tesseract. Por defecto: eng.")
    parser.add_argument(
        "--tesseract-cmd",
        default=None,
        help="Ruta a tesseract.exe si no está en PATH.",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_JSON),
        help="Ruta del JSON de salida.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Guarda imágenes preprocesadas en ocr_debug/.",
    )
    parser.add_argument(
        "--resolve",
        action="store_true",
        help="Además del OCR, intenta resolver ingredientes con ingredient_engine.py.",
    )
    parser.add_argument(
        "--with-context",
        action="store_true",
        help="Si se usa --resolve, añade contexto del catálogo.",
    )

    args = parser.parse_args()

    try:
        print("Ejecutando OCR...")
        ocr_result = extract_text_from_image(
            image_path=args.image,
            lang=args.lang,
            tesseract_cmd=args.tesseract_cmd,
            debug=args.debug,
        )

        final_result: Dict[str, Any] = {
            "ocr": ocr_result,
        }

        print("\nTexto OCR detectado:")
        print("-" * 80)
        print(ocr_result["text"] or "[SIN TEXTO]")
        print("-" * 80)
        print(f"Mejor variante: {ocr_result['best_variant']} | {ocr_result['best_config']}")

        if args.resolve:
            print("\nResolviendo ingredientes contra el catálogo...")
            resolved = resolve_ocr_text_if_possible(
                ocr_result["text"],
                with_context=args.with_context,
            )
            final_result["ingredient_resolution"] = resolved

            if resolved is None:
                print("No se pudo resolver: falta ingredient_engine.py o ingredient_catalogue.json.")
            else:
                for item in resolved.get("resolved_ingredients", []):
                    status = "REVISAR" if item.get("needs_review") else "OK"
                    print(
                        f"[{status}] {item.get('raw')} -> {item.get('canonical_inci')} "
                        f"({item.get('match_type')}, {item.get('confidence')})"
                    )

        output_path = Path(args.output)
        save_json(final_result, output_path)
        print(f"\nResultado guardado en: {output_path}")
        return 0

    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
