"""
extract_label_data.py

Extractor de datos de etiquetas cosméticas para análisis posterior.
NO intenta detectar nada: solo extrae todo lo que hay y lo vuelca a JSON + debug visual.

Por cada imagen genera:
  - <nombre>.json  con todos los datos crudos
  - <nombre>_debug.jpg  con anotaciones visuales

Al final genera:
  - all_labels.json  con todos los datos unificados

Uso:
    python extract_label_data.py --folder ./etiquetas

    # Con escala personalizada (default 2.0, sube si el texto es muy pequeño):
    python extract_label_data.py --folder ./etiquetas --scale 2.0

Dependencias:
    pip install pytesseract pillow opencv-python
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

WINDOWS_TESSERACT = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}

HEADER_WORDS = [
    "ingredientes", "ingredients", "ingredient",
    "ingrédients", "ingredienti", "bestandteile", "inhaltsstoffe",
    "składniki", "ingrediënten", "ingredienser",
    "ainesosat", "összetevők",
    "inci", "composition", "composición", "composicion",
]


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


def header_score(line_text: str) -> float:
    tokens = normalise(line_text).split()
    best = 0.0
    for token in tokens:
        if len(token) < 4:
            continue
        for hw in HEADER_WORDS:
            hw_n = normalise(hw)
            dist = edit_distance(token, hw_n)
            if dist <= 2:
                best = max(best, 1.0 - dist / max(len(hw_n), 1))
    return round(best, 3)


# ---------------------------------------------------------------------------
# Preprocesado
# ---------------------------------------------------------------------------

def correct_orientation(bgr: np.ndarray) -> Tuple[np.ndarray, int]:
    """Devuelve (imagen corregida, ángulo detectado)."""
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
    rotated = cv2.warpAffine(bgr, M, (new_w, new_h),
                             flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rotated, angle


def binarise(bgr: np.ndarray) -> Tuple[np.ndarray, bool]:
    """
    Devuelve (binaria con texto=0 fondo=255, fue_invertida).
    Funciona tanto con fondo claro como oscuro.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    binary = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
        31, 11,
    )
    inverted = False
    if np.mean(binary) < 127:
        binary = cv2.bitwise_not(binary)
        inverted = True
    return binary, inverted


# ---------------------------------------------------------------------------
# OCR
# ---------------------------------------------------------------------------

def run_ocr(binary: np.ndarray, lang: str, psm: int) -> dict:
    config = f"--oem 3 --psm {psm}"
    return pytesseract.image_to_data(
        Image.fromarray(binary), lang=lang, config=config, output_type=Output.DICT
    )


def ocr_to_lines(data: dict) -> List[dict]:
    grouped: dict = {}
    for i in range(len(data["text"])):
        word = str(data["text"][i]).strip()
        conf = float(data["conf"][i]) if str(data["conf"][i]) != "-1" else -1.0
        if not word or conf < 0:
            continue
        key = (int(data["block_num"][i]), int(data["par_num"][i]), int(data["line_num"][i]))
        grouped.setdefault(key, []).append({
            "text":   word,
            "conf":   round(conf, 1),
            "x":      int(data["left"][i]),
            "y":      int(data["top"][i]),
            "right":  int(data["left"][i]) + int(data["width"][i]),
            "bottom": int(data["top"][i]) + int(data["height"][i]),
        })

    lines = []
    for key, words in grouped.items():
        words.sort(key=lambda w: w["x"])
        x      = min(w["x"]      for w in words)
        y      = min(w["y"]      for w in words)
        right  = max(w["right"]  for w in words)
        bottom = max(w["bottom"] for w in words)
        avg_conf = round(sum(w["conf"] for w in words) / len(words), 1)
        lines.append({
            "block_par_line": list(key),
            "text":      " ".join(w["text"] for w in words),
            "x": x, "y": y, "right": right, "bottom": bottom,
            "height":    bottom - y,
            "width":     right - x,
            "avg_conf":  avg_conf,
            "word_count": len(words),
            "char_count": sum(len(w["text"]) for w in words),
            "comma_count": " ".join(w["text"] for w in words).count(","),
            "has_colon":  ":" in " ".join(w["text"] for w in words),
            "header_score": header_score(" ".join(w["text"] for w in words)),
        })

    lines.sort(key=lambda l: (l["y"], l["x"]))

    # Añadir gap respecto a la línea anterior
    for i, line in enumerate(lines):
        if i == 0:
            line["gap_from_prev"] = 0
        else:
            line["gap_from_prev"] = line["y"] - lines[i - 1]["bottom"]

    return lines


# ---------------------------------------------------------------------------
# Proyecciones
# ---------------------------------------------------------------------------

def compute_projections(binary: np.ndarray) -> dict:
    """
    Calcula proyecciones horizontal y vertical y extrae métricas de gaps.
    Todo en coordenadas de la imagen escalada.
    """
    h_proj = np.sum(binary == 0, axis=1).astype(int).tolist()
    v_proj = np.sum(binary == 0, axis=0).astype(int).tolist()

    # Detectar "runs" de filas vacías (gaps) en la proyección horizontal
    gaps = []
    silence_start = None
    for row, val in enumerate(h_proj):
        if val == 0:
            if silence_start is None:
                silence_start = row
        else:
            if silence_start is not None:
                gaps.append({
                    "start_row": silence_start,
                    "end_row":   row - 1,
                    "height_px": row - silence_start,
                })
                silence_start = None
    if silence_start is not None:
        gaps.append({
            "start_row": silence_start,
            "end_row":   len(h_proj) - 1,
            "height_px": len(h_proj) - silence_start,
        })

    gap_heights = [g["height_px"] for g in gaps]
    return {
        # Guardamos versión resumida (cada 4 filas) para no inflar el JSON
        "h_proj_sampled": h_proj[::4],
        "v_proj_sampled": v_proj[::4],
        "h_proj_full_len": len(h_proj),
        "v_proj_full_len": len(v_proj),
        "gaps": gaps,
        "gap_stats": {
            "count":   len(gap_heights),
            "min":     int(min(gap_heights)) if gap_heights else 0,
            "max":     int(max(gap_heights)) if gap_heights else 0,
            "median":  int(np.median(gap_heights)) if gap_heights else 0,
            "mean":    round(float(np.mean(gap_heights)), 1) if gap_heights else 0,
            "p75":     int(np.percentile(gap_heights, 75)) if gap_heights else 0,
            "p90":     int(np.percentile(gap_heights, 90)) if gap_heights else 0,
        },
    }


# ---------------------------------------------------------------------------
# Análisis de líneas: métricas entre líneas consecutivas
# ---------------------------------------------------------------------------

def analyse_line_gaps(lines: List[dict]) -> dict:
    """
    Estudia los gaps entre líneas OCR consecutivas.
    Útil para ver si hay un umbral natural de separación.
    """
    gaps = [l["gap_from_prev"] for l in lines[1:]]
    if not gaps:
        return {}
    return {
        "between_line_gaps": gaps,
        "min":    int(min(gaps)),
        "max":    int(max(gaps)),
        "median": int(np.median(gaps)),
        "mean":   round(float(np.mean(gaps)), 1),
        "p75":    int(np.percentile(gaps, 75)),
        "p90":    int(np.percentile(gaps, 90)),
        "p95":    int(np.percentile(gaps, 95)),
    }


# ---------------------------------------------------------------------------
# Debug visual
# ---------------------------------------------------------------------------

def draw_debug(
    bgr: np.ndarray,
    binary: np.ndarray,
    lines: List[dict],
    output_path: Path,
) -> None:
    debug = bgr.copy()
    img_h, img_w = debug.shape[:2]

    # Proyección horizontal en margen derecho (últimos 100px)
    h_proj = np.sum(binary == 0, axis=1)
    proj_w = min(100, img_w // 6)
    max_val = max(h_proj.max(), 1)
    for row, val in enumerate(h_proj):
        if row >= img_h:
            break
        bar = int(val / max_val * proj_w)
        cv2.line(debug,
                 (img_w - proj_w, row),
                 (img_w - proj_w + bar, row),
                 (180, 180, 180), 1)

    # Líneas OCR coloreadas por header_score
    for i, line in enumerate(lines):
        sc = line["header_score"]
        if sc >= 0.85:
            color = (0, 220, 0)      # verde brillante = header claro
            thickness = 3
        elif sc >= 0.60:
            color = (0, 180, 255)    # naranja = candidato débil
            thickness = 2
        else:
            color = (200, 200, 200)  # gris = línea normal
            thickness = 1

        cv2.rectangle(debug,
                      (line["x"], line["y"]),
                      (line["right"], line["bottom"]),
                      color, thickness)

        # Etiqueta con índice, gap y score de header (solo para candidatos)
        if sc >= 0.60:
            label = f"L{i} sc={sc:.2f}"
            _lbl(debug, label, line["x"], line["y"], color)
        elif i > 0:
            # Para líneas normales solo mostramos el gap
            gap = line["gap_from_prev"]
            if gap > 5:
                _lbl(debug, f"gap={gap}", line["x"], line["y"], (100, 100, 200))

    cv2.imwrite(str(output_path), debug)


def _lbl(img, text, x, y, color):
    f = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), bl = cv2.getTextSize(text, f, 0.38, 1)
    yt = max(0, y - th - bl - 2)
    cv2.rectangle(img, (x, yt), (x + tw + 4, yt + th + bl + 3), color, -1)
    cv2.putText(img, text, (x + 2, yt + th + 1), f, 0.38, (255, 255, 255), 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Proceso de una imagen
# ---------------------------------------------------------------------------

def process_image(
    image_path: Path,
    output_dir: Path,
    scale: float,
    lang: str,
    psm: int,
) -> dict:
    print(f"  Procesando: {image_path.name} ...", end=" ", flush=True)

    orig = cv2.imread(str(image_path))
    if orig is None:
        print("ERROR: no se pudo leer")
        return {"file": image_path.name, "error": "no se pudo leer la imagen"}

    orig_h, orig_w = orig.shape[:2]

    # Escalar
    bgr = cv2.resize(orig, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # Orientación
    bgr, rotation_applied = correct_orientation(bgr)
    scaled_h, scaled_w = bgr.shape[:2]

    # Binarizar
    binary, was_inverted = binarise(bgr)

    # OCR
    ocr_data = run_ocr(binary, lang=lang, psm=psm)
    lines = ocr_to_lines(ocr_data)

    # Proyecciones
    projections = compute_projections(binary)

    # Análisis de gaps entre líneas
    line_gap_stats = analyse_line_gaps(lines)

    # Candidatos a header (score >= 0.5)
    header_candidates = [
        {"line_index": i, "text": l["text"], "score": l["header_score"],
         "y": l["y"], "bottom": l["bottom"]}
        for i, l in enumerate(lines) if l["header_score"] >= 0.5
    ]

    # Debug visual
    debug_path = output_dir / f"{image_path.stem}_debug.jpg"
    draw_debug(bgr, binary, lines, debug_path)

    # JSON individual
    data = {
        "file":             image_path.name,
        "original_size":    {"w": orig_w, "h": orig_h},
        "scaled_size":      {"w": scaled_w, "h": scaled_h},
        "scale":            scale,
        "rotation_applied": rotation_applied,
        "binarise_inverted": was_inverted,
        "total_lines":      len(lines),
        "header_candidates": header_candidates,
        "line_gap_stats":   line_gap_stats,
        "projections":      projections,
        "lines":            lines,
        "debug_image":      str(debug_path),
    }

    json_path = output_dir / f"{image_path.stem}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"OK  ({len(lines)} líneas, {len(header_candidates)} candidatos header)")
    return data


# ---------------------------------------------------------------------------
# Entrada principal
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Extrae datos de etiquetas cosméticas para análisis."
    )
    parser.add_argument("--folder", required=True,
                        help="Carpeta con las imágenes de etiquetas.")
    parser.add_argument("--output", default=None,
                        help="Carpeta de salida (default: <folder>/extracted)")
    parser.add_argument("--scale", type=float, default=2.0,
                        help="Factor de escala para OCR (default 2.0)")
    parser.add_argument("--lang", default="eng",
                        help="Idioma Tesseract (default: eng)")
    parser.add_argument("--psm", type=int, default=6,
                        help="PSM de Tesseract (default: 6)")
    parser.add_argument("--tesseract-cmd", default=None)
    args = parser.parse_args(argv)

    if args.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = args.tesseract_cmd
    elif WINDOWS_TESSERACT.exists():
        pytesseract.pytesseract.tesseract_cmd = str(WINDOWS_TESSERACT)

    folder = Path(args.folder).resolve()
    if not folder.is_dir():
        raise SystemExit(f"ERROR: la carpeta no existe: {folder}")

    output_dir = Path(args.output).resolve() if args.output else folder / "extracted"
    output_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        raise SystemExit(f"No se encontraron imágenes en: {folder}")

    print(f"\nEncontradas {len(images)} imágenes en {folder}")
    print(f"Salida en: {output_dir}\n")

    all_data = []
    for img_path in images:
        data = process_image(img_path, output_dir, args.scale, args.lang, args.psm)
        all_data.append(data)

    # JSON unificado (sin las proyecciones completas para no hacerlo enorme)
    summary = []
    for d in all_data:
        s = {k: v for k, v in d.items() if k not in ("lines", "projections")}
        # Incluimos solo las primeras 60 líneas para el resumen
        s["lines_preview"] = d.get("lines", [])[:60]
        # Stats de proyección sin los arrays completos
        s["projection_gap_stats"] = d.get("projections", {}).get("gap_stats", {})
        summary.append(s)

    all_json_path = output_dir / "all_labels.json"
    with open(all_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n✓ JSON unificado: {all_json_path}")
    print(f"✓ JSONs individuales + imágenes debug en: {output_dir}")
    print(f"\nTotal procesadas: {len(all_data)}")


if __name__ == "__main__":
    main()
