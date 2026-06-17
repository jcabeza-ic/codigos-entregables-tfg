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
    from pytesseract import Output
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("Falta pytesseract. Instala con: pip install pytesseract") from exc


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_TESSERACT_CMD = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
DEFAULT_OUTPUT_JSON = BASE_DIR / "ocr_result.json"
DEFAULT_DEBUG_DIR = BASE_DIR / "ocr_debug"
DEFAULT_HIGHLIGHT_OUTPUT = BASE_DIR / "ocr_doubtful_highlight.png"

DEFAULT_TESSERACT_CONFIGS = [
    "--oem 3 --psm 6",
    "--oem 3 --psm 11",
]


def configure_tesseract(tesseract_cmd: Optional[str] = None) -> None:
    if tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
        return

    if os.name == "nt" and Path(DEFAULT_TESSERACT_CMD).exists():
        pytesseract.pytesseract.tesseract_cmd = DEFAULT_TESSERACT_CMD


def check_tesseract_available() -> str:
    try:
        return str(pytesseract.get_tesseract_version())
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "No se ha podido ejecutar Tesseract. "
            "Instala Tesseract OCR y/o configura la ruta con --tesseract-cmd."
        ) from exc


def load_image_cv(image_path: Path):
    if cv2 is None:
        raise RuntimeError("Falta OpenCV. Instala con: pip install opencv-python")

    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {image_path}")
    return image


def resize_if_small(gray, target_width: int = 1600):
    height, width = gray.shape[:2]
    if width >= target_width:
        return gray
    scale = target_width / max(width, 1)
    new_size = (target_width, int(height * scale))
    return cv2.resize(gray, new_size, interpolation=cv2.INTER_CUBIC)


def preprocess_variants(image_path: Path, debug_dir: Optional[Path] = None) -> Tuple[List[Tuple[str, Any]], Any]:
    image = load_image_cv(image_path)
    h0, w0 = image.shape[:2]
    if w0 < 1600:
        scale = 1600 / max(w0, 1)
        image = cv2.resize(image, (1600, int(h0 * scale)), interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    variants: List[Tuple[str, Any]] = []
    variants.append(("gray", gray))

    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    variants.append(("blur", blur))

    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants.append(("otsu", otsu))

    adaptive = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )
    variants.append(("adaptive", adaptive))

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contrast = clahe.apply(gray)
    variants.append(("contrast", contrast))

    if np is not None:
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        sharpened = cv2.filter2D(gray, -1, kernel)
        variants.append(("sharpened", sharpened))

    if debug_dir:
        debug_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(debug_dir / "base_for_highlight.png"), image)
        for name, variant in variants:
            cv2.imwrite(str(debug_dir / f"{name}.png"), variant)

    return variants, image


def clean_ocr_text(text: str) -> str:
    text = text.replace("\r", "\n")
    text = re.sub(r"[\t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ ]{2,}", " ", text)
    return text.strip()


def text_quality_score(text: str) -> float:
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
    return pytesseract.image_to_string(image, lang=lang, config=config)


def run_tesseract_data_on_image(image, lang: str = "eng", config: str = "--oem 3 --psm 6") -> Dict[str, List[Any]]:
    return pytesseract.image_to_data(image, lang=lang, config=config, output_type=Output.DICT)


def extract_text_from_image(
    image_path: str | Path,
    lang: str = "eng",
    tesseract_cmd: Optional[str] = None,
    debug: bool = False,
) -> Dict[str, Any]:
    configure_tesseract(tesseract_cmd)
    version = check_tesseract_available()

    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"No existe la imagen: {image_path}")

    debug_dir = DEFAULT_DEBUG_DIR if debug else None
    variants, base_image = preprocess_variants(image_path, debug_dir=debug_dir)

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
        "_variants": variants,
        "_base_image": base_image,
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


def normalise_token(value: str) -> str:
    value = value.upper().strip()
    value = value.replace("!", "I").replace("|", "I").replace("0", "O")
    value = re.sub(r"[^A-Z0-9]+", "", value)
    return value


def tokens_from_text(value: str) -> List[str]:
    raw_tokens = re.findall(r"[A-Za-z0-9]+", value or "")
    tokens = [normalise_token(token) for token in raw_tokens]
    return [t for t in tokens if t]


def build_ocr_word_entries(data: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    n = len(data.get("text", []))
    for i in range(n):
        text = (data["text"][i] or "").strip()
        if not text:
            continue
        conf_raw = data.get("conf", [])[i]
        try:
            conf = float(conf_raw)
        except Exception:
            conf = -1.0
        if conf < 0:
            continue
        norm = normalise_token(text)
        if not norm:
            continue
        entry = {
            "text": text,
            "norm": norm,
            "left": int(data["left"][i]),
            "top": int(data["top"][i]),
            "width": int(data["width"][i]),
            "height": int(data["height"][i]),
            "conf": conf,
            "line_id": (
                int(data.get("block_num", [0])[i]),
                int(data.get("par_num", [0])[i]),
                int(data.get("line_num", [0])[i]),
            ),
        }
        entries.append(entry)
    return entries


def group_entries_by_line(entries: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    grouped: Dict[Tuple[int, int, int], List[Dict[str, Any]]] = {}
    for entry in entries:
        grouped.setdefault(entry["line_id"], []).append(entry)
    lines = []
    for _, line_entries in sorted(grouped.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        line_entries.sort(key=lambda e: e["left"])
        lines.append(line_entries)
    return lines


def find_best_span_in_line(line_entries: List[Dict[str, Any]], target_tokens: List[str]) -> Optional[Tuple[int, int, float]]:
    if not line_entries or not target_tokens:
        return None

    line_tokens = [entry["norm"] for entry in line_entries]

    # Caso fácil: secuencia exacta contigua.
    for start in range(len(line_tokens)):
        for span_len in range(1, min(len(target_tokens) + 3, len(line_tokens) - start + 1)):
            window = line_tokens[start : start + span_len]
            joined_window = " ".join(window)
            joined_target = " ".join(target_tokens)
            if joined_target and joined_target in joined_window:
                return start, start + span_len - 1, 1.0

    # Búsqueda aproximada por solapamiento de tokens.
    target_set = set(target_tokens)
    best: Optional[Tuple[int, int, float]] = None
    for start in range(len(line_tokens)):
        for end in range(start, min(len(line_tokens), start + max(len(target_tokens) + 4, 6))):
            window = line_tokens[start : end + 1]
            window_set = set(window)
            overlap = len(target_set & window_set)
            if overlap == 0:
                continue
            precision = overlap / max(len(window_set), 1)
            recall = overlap / max(len(target_set), 1)
            score = 0.6 * recall + 0.4 * precision
            if best is None or score > best[2]:
                best = (start, end, score)
    return best


def find_boxes_for_doubtful_ingredient(
    raw_ingredient: str,
    line_groups: List[List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    target_tokens = tokens_from_text(raw_ingredient)
    if not target_tokens:
        return []

    best_match: Optional[Tuple[List[Dict[str, Any]], int, int, float]] = None
    for line_entries in line_groups:
        span = find_best_span_in_line(line_entries, target_tokens)
        if span is None:
            continue
        start, end, score = span
        if score < 0.45:
            continue
        if best_match is None or score > best_match[3]:
            best_match = (line_entries, start, end, score)

    if best_match is None:
        return []

    line_entries, start, end, _score = best_match
    return line_entries[start : end + 1]


def draw_highlight_for_boxes(image, boxes: List[Dict[str, Any]], label: str, color=(0, 215, 255)) -> Tuple[int, int, int, int]:
    if not boxes:
        raise ValueError("No hay cajas para resaltar")

    x1 = min(box["left"] for box in boxes)
    y1 = min(box["top"] for box in boxes)
    x2 = max(box["left"] + box["width"] for box in boxes)
    y2 = max(box["top"] + box["height"] for box in boxes)

    pad_x = 4
    pad_y = 3
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(image.shape[1] - 1, x2 + pad_x)
    y2 = min(image.shape[0] - 1, y2 + pad_y)

    overlay = image.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, thickness=-1)
    alpha = 0.18
    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)

    underline_y = min(image.shape[0] - 1, y2 + 3)
    cv2.line(image, (x1, underline_y), (x2, underline_y), (0, 0, 255), thickness=3)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness=2)

    label_text = (label[:45] + "…") if len(label) > 46 else label
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.45
    thickness = 1
    text_size, _ = cv2.getTextSize(label_text, font, font_scale, thickness)
    text_w, text_h = text_size
    text_x = x1
    text_y = max(16, y1 - 6)
    box_y1 = max(0, text_y - text_h - 4)
    box_y2 = text_y + 4
    box_x2 = min(image.shape[1] - 1, text_x + text_w + 6)
    cv2.rectangle(image, (text_x, box_y1), (box_x2, box_y2), color, thickness=-1)
    cv2.putText(image, label_text, (text_x + 3, text_y), font, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)

    return x1, y1, x2, y2


def build_doubtful_highlight_image(
    ocr_result: Dict[str, Any],
    resolved: Dict[str, Any],
    output_path: Path,
    lang: str = "eng",
) -> Optional[Dict[str, Any]]:
    doubtful_items = [
        item for item in (resolved or {}).get("resolved_ingredients", [])
        if isinstance(item, dict) and item.get("needs_review") and item.get("raw")
    ]
    if not doubtful_items:
        return None

    variants = ocr_result.get("_variants") or []
    variant_map = {name: img for name, img in variants}
    best_variant_name = ocr_result.get("best_variant")
    best_variant_image = variant_map.get(best_variant_name)
    base_image = ocr_result.get("_base_image")
    best_config = ocr_result.get("best_config") or DEFAULT_TESSERACT_CONFIGS[0]

    if best_variant_image is None or base_image is None:
        return None

    data = run_tesseract_data_on_image(best_variant_image, lang=lang, config=best_config)
    entries = build_ocr_word_entries(data)
    line_groups = group_entries_by_line(entries)

    annotated = base_image.copy()
    matches: List[Dict[str, Any]] = []

    for idx, item in enumerate(doubtful_items, start=1):
        boxes = find_boxes_for_doubtful_ingredient(item.get("raw", ""), line_groups)
        if not boxes:
            matches.append(
                {
                    "raw": item.get("raw"),
                    "canonical_inci": item.get("canonical_inci"),
                    "matched": False,
                }
            )
            continue

        x1, y1, x2, y2 = draw_highlight_for_boxes(annotated, boxes, f"Dudoso {idx}: {item.get('raw', '')}")
        matches.append(
            {
                "raw": item.get("raw"),
                "canonical_inci": item.get("canonical_inci"),
                "matched": True,
                "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), annotated)

    return {
        "image_path": str(output_path),
        "total_doubtful": len(doubtful_items),
        "matched_boxes": sum(1 for item in matches if item.get("matched")),
        "items": matches,
    }


def strip_private_ocr_fields(ocr_result: Dict[str, Any]) -> Dict[str, Any]:
    return {
        key: value
        for key, value in ocr_result.items()
        if not key.startswith("_")
    }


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
    parser.add_argument(
        "--highlight-output",
        default=str(DEFAULT_HIGHLIGHT_OUTPUT),
        help="Ruta de la imagen de salida con ingredientes dudosos resaltados.",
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
            "ocr": strip_private_ocr_fields(ocr_result),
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

                print("\nGenerando imagen con ingredientes dudosos resaltados...")
                doubtful_preview = build_doubtful_highlight_image(
                    ocr_result,
                    resolved,
                    output_path=Path(args.highlight_output),
                    lang=args.lang,
                )
                final_result["doubtful_highlight"] = doubtful_preview
                if doubtful_preview:
                    print(f"Imagen resaltada guardada en: {doubtful_preview['image_path']}")
                    print(
                        f"Ingredientes dudosos detectados: {doubtful_preview['total_doubtful']} | "
                        f"Resaltados en imagen: {doubtful_preview['matched_boxes']}"
                    )
                else:
                    print("No había ingredientes dudosos o no se pudo generar la imagen resaltada.")

        output_path = Path(args.output)
        save_json(final_result, output_path)
        print(f"\nResultado guardado en: {output_path}")
        return 0

    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
