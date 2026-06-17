"""
ingredient_block_detector.py

Detecta la región de ingredientes en una etiqueta cosmética.

Lo que aprendimos del análisis de 36 imágenes reales:
  1. scale=2.0 falla en muchas imágenes → usar 3.0, reintentar con psm=11 si no hay header
  2. Los gaps entre líneas OCR son negativos (solapamiento) → INÚTILES para cortar el bloque
  3. La proyección horizontal de píxeles binarizados SÍ funciona para encontrar el corte
  4. Hay falsos positivos de header ("NATURAL ORIGIN INGREDIENTS", "ingredientes derivados")
     → el header real tiene ':' o es línea corta sin lista ya dentro
  5. La proyección hay que acotarla a la columna X del header, no a toda la imagen

Flujo:
  1. Escalar a 3.0 + corregir orientación
  2. Binarizar (funciona con fondo claro y oscuro)
  3. OCR con psm=6; si no hay header → reintentar con psm=11
  4. Elegir el header correcto (desambiguando falsos positivos)
  5. Proyección horizontal acotada a la franja X del header → corte preciso del bloque
  6. Proyección vertical en esa franja → recorte lateral ajustado

Uso:
    python ingredient_block_detector.py --image etiqueta.jpg
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

try:
    import pytesseract
    from pytesseract import Output
except ImportError as exc:
    raise SystemExit("pip install pytesseract pillow opencv-python") from exc


# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------

WINDOWS_TESSERACT = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")

HEADER_WORDS = [
    "ingredientes", "ingredients", "ingredient",
    "ingrédients", "ingredienti", "bestandteile", "inhaltsstoffe",
    "składniki", "ingrediënten", "ingredienser",
    "ainesosat", "összetevők",
    "inci", "composition", "composición", "composicion",
]

MAX_EDIT_DISTANCE = 2
DEFAULT_SCALE     = 3.0
DEFAULT_PADDING   = 15


# ---------------------------------------------------------------------------
# Texto
# ---------------------------------------------------------------------------

def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]


def word_header_score(token: str) -> float:
    """Cuánto se parece un token a una palabra de cabecera (0-1)."""
    if len(token) < 4:
        return 0.0
    best = 0.0
    for hw in HEADER_WORDS:
        hw_n = normalise(hw)
        dist = edit_distance(token, hw_n)
        if dist <= MAX_EDIT_DISTANCE:
            best = max(best, 1.0 - dist / max(len(hw_n), 1))
    return best


def line_header_score(line_text: str) -> float:
    return max((word_header_score(t) for t in normalise(line_text).split()), default=0.0)


def is_false_positive_header(line: dict) -> bool:
    """
    Del análisis: falsos positivos típicos son líneas que contienen
    'ingredientes' pero en contexto descriptivo, no como título.
    Señales de falso positivo:
      - Más de 8 palabras Y sin ':' → es texto corrido, no título
      - Contiene palabras típicas de contexto descriptivo
    """
    text_low = line["text"].lower()
    false_contexts = [
        "derivad", "deriv", "natural origin", "organic ingredient",
        "sourced ingredient", "naturally derived", "sourced from",
        "contiene ingredient", "contém ingredient",
    ]
    for fc in false_contexts:
        if fc in text_low:
            return True
    # Línea muy larga sin dos puntos → probablemente texto corrido
    if line["word_count"] > 8 and not line["has_colon"]:
        return True
    return False


# ---------------------------------------------------------------------------
# Preprocesado
# ---------------------------------------------------------------------------

def correct_orientation(bgr: np.ndarray) -> Tuple[np.ndarray, int]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    try:
        osd = pytesseract.image_to_osd(
            Image.fromarray(gray),
            config="--psm 0 -c min_characters_to_try=5",
            output_type=Output.DICT,
        )
        angle = int(osd.get("rotate", 0))
    except Exception:
        return bgr, 0

    if angle == 0:
        return bgr, 0

    h, w = bgr.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, -angle, 1.0)
    cos_a, sin_a = abs(M[0, 0]), abs(M[0, 1])
    new_w = int(h * sin_a + w * cos_a)
    new_h = int(h * cos_a + w * sin_a)
    M[0, 2] += (new_w - w) / 2
    M[1, 2] += (new_h - h) / 2
    return cv2.warpAffine(bgr, M, (new_w, new_h),
                          flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), angle


def binarise(bgr: np.ndarray) -> np.ndarray:
    """Texto negro (0) sobre fondo blanco (255), independiente del fondo original."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    binary = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11,
    )
    if np.mean(binary) < 127:
        binary = cv2.bitwise_not(binary)
    return binary


# ---------------------------------------------------------------------------
# OCR
# ---------------------------------------------------------------------------

def run_ocr(binary: np.ndarray, lang: str, psm: int) -> List[dict]:
    config = f"--oem 3 --psm {psm}"
    data = pytesseract.image_to_data(
        Image.fromarray(binary), lang=lang, config=config, output_type=Output.DICT
    )
    grouped: dict = {}
    for i in range(len(data["text"])):
        word = str(data["text"][i]).strip()
        conf = float(data["conf"][i]) if str(data["conf"][i]) != "-1" else -1.0
        if not word or conf < 0:
            continue
        key = (int(data["block_num"][i]), int(data["par_num"][i]), int(data["line_num"][i]))
        grouped.setdefault(key, []).append({
            "text":   word,
            "x":      int(data["left"][i]),
            "y":      int(data["top"][i]),
            "right":  int(data["left"][i]) + int(data["width"][i]),
            "bottom": int(data["top"][i]) + int(data["height"][i]),
        })

    lines = []
    for words in grouped.values():
        words.sort(key=lambda w: w["x"])
        text = " ".join(w["text"] for w in words)
        lines.append({
            "text":       text,
            "x":          min(w["x"]      for w in words),
            "y":          min(w["y"]      for w in words),
            "right":      max(w["right"]  for w in words),
            "bottom":     max(w["bottom"] for w in words),
            "word_count": len(words),
            "has_colon":  ":" in text,
            "header_score": line_header_score(text),
        })

    return sorted(lines, key=lambda l: (l["y"], l["x"]))


def find_header(lines: List[dict]) -> Optional[int]:
    """
    Elige el mejor candidato a header descartando falsos positivos.
    Si hay empate de score, prefiere el que tiene ':' o es línea más corta.
    """
    candidates = [
        (i, l) for i, l in enumerate(lines)
        if l["header_score"] >= 0.75 and not is_false_positive_header(l)
    ]
    if not candidates:
        return None

    def rank(item):
        i, l = item
        score = l["header_score"]
        has_colon = 1 if l["has_colon"] else 0
        short_line = 1 if l["word_count"] <= 5 else 0
        return (score + has_colon * 0.1 + short_line * 0.05)

    candidates.sort(key=rank, reverse=True)
    return candidates[0][0]


# ---------------------------------------------------------------------------
# Proyección de píxeles (el núcleo del corte preciso)
# ---------------------------------------------------------------------------

def get_column_range(header_line: dict, img_w: int, margin_factor: float = 0.15) -> Tuple[int, int]:
    """
    Rango de columnas donde buscar el bloque: ancho del header con un margen.
    Así evitamos contaminar la proyección con códigos de barras u otras columnas.
    """
    hdr_w = header_line["right"] - header_line["x"]
    margin = int(hdr_w * margin_factor)
    col_left  = max(0,       header_line["x"]     - margin)
    col_right = min(img_w-1, header_line["right"]  + margin)
    return col_left, col_right


def horizontal_projection_in_columns(
    binary: np.ndarray,
    col_left: int,
    col_right: int,
) -> np.ndarray:
    """Píxeles de texto (=0) por fila, solo dentro del rango de columnas."""
    strip = binary[:, col_left:col_right]
    return np.sum(strip == 0, axis=1).astype(np.float32)


def estimate_typical_line_gap(h_proj: np.ndarray, start_row: int, sample_px: int = 300) -> int:
    """
    Mide los valles de silencio dentro de las primeras sample_px filas desde start_row.
    Devuelve la mediana de esos gaps → gap típico entre líneas de la lista.
    """
    end = min(start_row + sample_px, len(h_proj))
    gaps = []
    silence_start = None
    for row in range(start_row, end):
        if h_proj[row] == 0:
            if silence_start is None:
                silence_start = row
        else:
            if silence_start is not None:
                gaps.append(row - silence_start)
                silence_start = None
    if not gaps:
        return max(4, sample_px // 15)
    return max(2, int(np.median(gaps)))


def find_block_end(
    h_proj: np.ndarray,
    start_row: int,
    typical_gap: int,
    gap_multiplier: float = 2.5,
) -> Tuple[int, str]:
    """
    Recorre desde start_row buscando el primer silencio mayor que
    typical_gap * gap_multiplier. Ese es el fin del bloque.
    """
    max_gap = max(typical_gap * gap_multiplier, 8)
    silence_start = None

    for row in range(start_row, len(h_proj)):
        if h_proj[row] == 0:
            if silence_start is None:
                silence_start = row
            elif (row - silence_start) >= max_gap:
                return silence_start, f"valle {row - silence_start:.0f}px >= umbral {max_gap:.0f}px (gap_típico={typical_gap}px)"
        else:
            silence_start = None

    return len(h_proj), "fin de imagen"


def find_lateral_bounds(
    binary: np.ndarray,
    start_row: int,
    end_row: int,
    col_left: int,
    col_right: int,
) -> Tuple[int, int]:
    """
    Dentro de la franja [start_row, end_row] y [col_left, col_right],
    ajusta los laterales al texto real (ignora columnas vacías en los bordes).
    """
    strip = binary[start_row:end_row, col_left:col_right]
    v_proj = np.sum(strip == 0, axis=0)
    active = np.where(v_proj > 0)[0]
    if len(active) == 0:
        return col_left, col_right
    return col_left + int(active[0]), col_left + int(active[-1])


# ---------------------------------------------------------------------------
# Detección principal
# ---------------------------------------------------------------------------

def detect(
    image_path: Path,
    lang: str         = "eng",
    scale: float      = DEFAULT_SCALE,
    padding: int      = DEFAULT_PADDING,
    gap_multiplier: float = 2.5,
    debug_image: Optional[Path] = None,
    crop_output: Optional[Path] = None,
    result_json: Optional[Path] = None,
    tesseract_cmd: Optional[str] = None,
) -> dict:

    if tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
    elif WINDOWS_TESSERACT.exists():
        pytesseract.pytesseract.tesseract_cmd = str(WINDOWS_TESSERACT)

    base = image_path.resolve().parent
    debug_image = debug_image or base / "debug_ingredients.jpg"
    crop_output = crop_output or base / "crop_ingredients.jpg"
    result_json = result_json or base / "detection_result.json"

    # --- Carga y escala ---
    orig = cv2.imread(str(image_path))
    if orig is None:
        raise FileNotFoundError(f"No se pudo abrir: {image_path}")

    bgr = cv2.resize(orig, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    bgr, rotation = correct_orientation(bgr)
    binary = binarise(bgr)
    img_h, img_w = binary.shape

    # --- OCR: primero psm=6, si no hay header → psm=11 ---
    lines = run_ocr(binary, lang=lang, psm=6)
    hdr_idx = find_header(lines)
    psm_used = 6

    if hdr_idx is None:
        lines = run_ocr(binary, lang=lang, psm=11)
        hdr_idx = find_header(lines)
        psm_used = 11

    if hdr_idx is None:
        result = {"detected": False, "reason": "no se encontró título de ingredientes (psm 6 y 11)"}
        _save_json(result_json, result)
        _draw_debug_fail(bgr, debug_image)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return result

    hdr = lines[hdr_idx]

    # --- Rango de columnas acotado al header ---
    col_left, col_right = get_column_range(hdr, img_w)

    # --- Proyección horizontal solo en esas columnas ---
    start_row = hdr["bottom"]
    h_proj = horizontal_projection_in_columns(binary, col_left, col_right)

    # --- Gap típico entre líneas de la lista ---
    typical_gap = estimate_typical_line_gap(h_proj, start_row)

    # --- Fin del bloque ---
    end_row, end_reason = find_block_end(h_proj, start_row, typical_gap, gap_multiplier)

    # --- Ajuste lateral ---
    final_left, final_right = find_lateral_bounds(binary, start_row, end_row, col_left, col_right)

    # --- Caja final con padding ---
    x1 = max(0,       final_left  - padding)
    y1 = max(0,       start_row   - padding)
    x2 = min(img_w-1, final_right + padding)
    y2 = min(img_h-1, end_row     + padding)

    crop_scaled   = (x1, y1, x2, y2)
    crop_original = (
        int(x1 / scale), int(y1 / scale),
        int(x2 / scale), int(y2 / scale),
    )

    # --- Guardar recorte a color ---
    cv2.imwrite(str(crop_output), bgr[y1:y2, x1:x2])

    # --- Debug visual ---
    _draw_debug(bgr, binary, hdr, h_proj, col_left, col_right,
                start_row, end_row, crop_scaled, typical_gap, debug_image)

    result = {
        "detected":        True,
        "header_text":     hdr["text"],
        "header_score":    round(hdr["header_score"], 3),
        "psm_used":        psm_used,
        "rotation":        rotation,
        "col_range":       [col_left, col_right],
        "typical_gap_px":  typical_gap,
        "end_reason":      end_reason,
        "crop_scaled":     crop_scaled,
        "crop_original":   crop_original,
        "scale":           scale,
        "debug_image":     str(debug_image),
        "crop_output":     str(crop_output),
    }
    _save_json(result_json, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


# ---------------------------------------------------------------------------
# Debug visual
# ---------------------------------------------------------------------------

def _draw_debug(bgr, binary, hdr, h_proj, col_left, col_right,
                start_row, end_row, crop_box, typical_gap, output_path):
    debug = bgr.copy()
    img_w = debug.shape[1]

    def lbl(img, text, x, y, color):
        f = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), bl = cv2.getTextSize(text, f, 0.45, 1)
        yt = max(0, y - th - bl - 3)
        cv2.rectangle(img, (x, yt), (x + tw + 4, yt + th + bl + 4), color, -1)
        cv2.putText(img, text, (x + 2, yt + th + 1), f, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    # Franja de columnas usada
    overlay = debug.copy()
    cv2.rectangle(overlay, (col_left, 0), (col_right, debug.shape[0]), (200, 240, 200), -1)
    cv2.addWeighted(overlay, 0.15, debug, 0.85, 0, debug)
    cv2.line(debug, (col_left,  0), (col_left,  debug.shape[0]), (100, 200, 100), 1)
    cv2.line(debug, (col_right, 0), (col_right, debug.shape[0]), (100, 200, 100), 1)

    # Proyección horizontal (en el margen derecho)
    proj_w = min(80, img_w // 8)
    max_val = max(h_proj.max(), 1)
    for row, val in enumerate(h_proj):
        if row >= debug.shape[0]:
            break
        bar = int(val / max_val * proj_w)
        cv2.line(debug, (img_w - proj_w, row), (img_w - proj_w + bar, row), (180, 180, 180), 1)

    # Header
    cv2.rectangle(debug, (hdr["x"], hdr["y"]), (hdr["right"], hdr["bottom"]), (0, 210, 0), 3)
    lbl(debug, f"HEADER score={hdr['header_score']:.2f}", hdr["x"], hdr["y"], (0, 150, 0))

    # Líneas de inicio y fin
    cv2.line(debug, (0, start_row), (img_w, start_row), (0, 200, 0),  2)
    cv2.line(debug, (0, end_row),   (img_w, end_row),   (0, 0, 220),  2)
    lbl(debug, f"START  gap_típico={typical_gap}px", 4, start_row, (0, 160, 0))
    lbl(debug, "END",                                  4, end_row,   (0, 0, 180))

    # Recorte final
    x1, y1, x2, y2 = crop_box
    cv2.rectangle(debug, (x1, y1), (x2, y2), (220, 0, 200), 3)
    lbl(debug, "CROP", x1, y1, (180, 0, 160))

    cv2.imwrite(str(output_path), debug)


def _draw_debug_fail(bgr, output_path):
    debug = bgr.copy()
    cv2.putText(debug, "NO HEADER FOUND", (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 220), 3, cv2.LINE_AA)
    cv2.imwrite(str(output_path), debug)


def _save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--image",          required=True)
    p.add_argument("--lang",           default="eng")
    p.add_argument("--scale",          type=float, default=DEFAULT_SCALE)
    p.add_argument("--padding",        type=int,   default=DEFAULT_PADDING)
    p.add_argument("--gap-multiplier", type=float, default=2.5)
    p.add_argument("--debug-image",    default=None)
    p.add_argument("--crop-output",    default=None)
    p.add_argument("--result-json",    default=None)
    p.add_argument("--tesseract-cmd",  default=None)
    args = p.parse_args(argv)

    try:
        detect(
            image_path     = Path(args.image),
            lang           = args.lang,
            scale          = args.scale,
            padding        = args.padding,
            gap_multiplier = args.gap_multiplier,
            debug_image    = Path(args.debug_image)  if args.debug_image  else None,
            crop_output    = Path(args.crop_output)  if args.crop_output  else None,
            result_json    = Path(args.result_json)  if args.result_json  else None,
            tesseract_cmd  = args.tesseract_cmd,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
