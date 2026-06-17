from __future__ import annotations

import argparse
import json
import os
import re
import sys
from difflib import SequenceMatcher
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


def build_tesseract_configs(
    psm: Optional[int] = None,
    try_extra_psm: bool = False,
) -> List[str]:
    """Construye la lista de configuraciones OCR que se probarán.

    - Si se pasa --psm, se fuerza solo ese modo.
    - Si no se pasa --psm, se prueban los modos recomendados para etiquetas
      recortadas: PSM 6 y PSM 11.
    - Con --try-extra-psm se añaden PSM 4 y PSM 12 para pruebas/debug.
    """
    if psm is not None:
        return [f"--oem 3 --psm {int(psm)}"]

    configs = list(DEFAULT_TESSERACT_CONFIGS)
    if try_extra_psm:
        for extra in ["--oem 3 --psm 4", "--oem 3 --psm 12"]:
            if extra not in configs:
                configs.append(extra)
    return configs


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

def draw_number_badge(
    image,
    number_text,
    anchor_x,
    anchor_y,
    bg_color,
    text_color=(0, 0, 0),
    font_scale=0.7,
    thickness=2,
):
    import cv2

    font = cv2.FONT_HERSHEY_SIMPLEX
    pad_x = 8
    pad_y = 6
    border_thickness = 2

    (tw, th), baseline = cv2.getTextSize(number_text, font, font_scale, thickness)

    box_w = tw + pad_x * 2
    box_h = th + baseline + pad_y * 2

    # arriba-izquierda del highlight, pero sin salir de la imagen
    x1 = max(0, anchor_x)
    y1 = max(0, anchor_y - box_h - 4)

    h, w = image.shape[:2]
    if x1 + box_w > w:
        x1 = max(0, w - box_w)
    if y1 < 0:
        y1 = min(max(0, anchor_y + 4), h - box_h)

    x2 = x1 + box_w
    y2 = y1 + box_h

    # rectángulo sólido
    cv2.rectangle(image, (x1, y1), (x2, y2), bg_color, -1)

    # borde negro para que se vea bien
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 0), border_thickness)

    # texto centrado verticalmente
    text_x = x1 + pad_x
    text_y = y1 + pad_y + th
    cv2.putText(image, number_text, (text_x, text_y), font, font_scale, text_color, thickness, cv2.LINE_AA)

    return (x1, y1, x2, y2)


def normalise_ci_colour_codes(text: str) -> str:
    """Corrige lecturas OCR típicas de colorantes cosméticos: Cl 19140, C! 42090, C| 19140 -> CI 19140.
    Solo actúa cuando empieza por C + posible letra/símbolo dudoso + espacio + número de al menos 2 cifras.
    """
    if not text:
        return text
    # C + l/I/1/!/| opcional + espacios + número => CI número
    return re.sub(r"\bC\s*[lLiI1!|]?\s+(?=\d{2,})", "CI ", text)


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



def ocr_order_stability_penalty(text: str, config: str) -> float:
    """Penaliza resultados con alto riesgo de desorden de lectura.

    En listas de ingredientes, --psm 11 puede dar una puntuación ligeramente
    mayor porque detecta más palabras sueltas, pero también puede romper el orden
    visual: Propylene / Glycol, Diazolidinyl / Urea, etc.

    Esta penalización no elimina --psm 11: simplemente exige que gane con margen.
    """
    penalty = 0.0
    normalized_config = config.lower()

    if "--psm 11" in normalized_config or "--psm 12" in normalized_config:
        penalty += 30.0

    lines = [line.strip() for line in text.splitlines()]
    non_empty = [line for line in lines if line]
    if not non_empty:
        return penalty + 100.0

    word_counts = [len(re.findall(r"[A-Za-z0-9]+", line)) for line in non_empty]
    short_lines = sum(1 for count in word_counts if count <= 1)
    short_ratio = short_lines / max(1, len(non_empty))
    if short_ratio >= 0.25 and len(non_empty) >= 6:
        penalty += 25.0

    blank_lines = sum(1 for line in lines if not line.strip())
    blank_ratio = blank_lines / max(1, len(lines))
    if blank_ratio >= 0.20 and len(lines) >= 8:
        penalty += 15.0

    suspicious_singletons = {"i", "l", "y", "po", "cl"}
    singleton_hits = sum(1 for line in non_empty if line.lower().strip(".,;:|! ") in suspicious_singletons)
    if singleton_hits:
        penalty += min(20.0, singleton_hits * 8.0)

    return penalty


def selection_score_for_ocr(text: str, config: str) -> float:
    return text_quality_score(text) - ocr_order_stability_penalty(text, config)


def run_tesseract_data_on_image(image, lang: str = "eng", config: str = "--oem 3 --psm 6") -> Dict[str, List[Any]]:
    return pytesseract.image_to_data(image, lang=lang, config=config, output_type=Output.DICT)


def extract_text_from_image(
    image_path: str | Path,
    lang: str = "eng",
    tesseract_cmd: Optional[str] = None,
    debug: bool = False,
    tesseract_configs: Optional[List[str]] = None,
) -> Dict[str, Any]:
    configure_tesseract(tesseract_cmd)
    version = check_tesseract_available()

    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"No existe la imagen: {image_path}")

    debug_dir = DEFAULT_DEBUG_DIR if debug else None
    variants, base_image = preprocess_variants(image_path, debug_dir=debug_dir)
    configs = list(tesseract_configs or DEFAULT_TESSERACT_CONFIGS)

    attempts: List[Dict[str, Any]] = []

    for variant_name, variant_image in variants:
        for config in configs:
            raw_text = run_tesseract_on_image(variant_image, lang=lang, config=config)
            cleaned_text = normalise_ci_colour_codes(clean_ocr_text(raw_text))
            raw_score = text_quality_score(cleaned_text)
            stability_penalty = ocr_order_stability_penalty(cleaned_text, config)
            selection_score = raw_score - stability_penalty
            attempts.append(
                {
                    "variant": variant_name,
                    "config": config,
                    "text": cleaned_text,
                    "score": selection_score,
                    "raw_score": raw_score,
                    "stability_penalty": stability_penalty,
                    "selection_score": selection_score,
                }
            )

    best = max(attempts, key=lambda item: item["selection_score"]) if attempts else {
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
        "raw_score": best.get("raw_score", best["score"]),
        "stability_penalty": best.get("stability_penalty", 0.0),
        "selection_score": best.get("selection_score", best["score"]),
        "configs_tried": configs,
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
    """Normaliza una palabra de OCR para poder compararla de forma tolerante."""
    value = (value or "").upper().strip()

    # Correcciones OCR típicas en etiquetas pequeñas.
    value = value.replace("!", "I").replace("|", "I").replace("0", "O")
    value = value.replace("Á", "A").replace("É", "E").replace("Í", "I").replace("Ó", "O").replace("Ú", "U")

    # Caso muy típico: Tesseract lee CI como CL por la similitud I/l.
    value = re.sub(r"\bCL\b", "CI", value)

    value = re.sub(r"[^A-Z0-9]+", "", value)
    return value


def tokens_from_text(value: str) -> List[str]:
    raw_tokens = re.findall(r"[A-Za-zÁÉÍÓÚáéíóú0-9]+", value or "")
    tokens = [normalise_token(token) for token in raw_tokens]
    return [token for token in tokens if token]


def bgr_to_hex(color: Tuple[int, int, int]) -> str:
    b, g, r = color
    return f"#{r:02X}{g:02X}{b:02X}"


# Colores BGR para OpenCV. Se devuelven también en HEX para que el frontend pueda pintar
# la lista de ingredientes dudosos con el mismo color que aparece en la imagen.
HIGHLIGHT_COLORS_BGR: List[Tuple[int, int, int]] = [
    (0, 215, 255),     # amarillo/naranja
    (255, 120, 0),     # azul
    (80, 220, 80),     # verde
    (255, 0, 255),     # magenta
    (0, 160, 255),     # naranja
    (180, 80, 255),    # violeta
    (0, 255, 255),     # amarillo
    (255, 180, 80),    # celeste
    (80, 80, 255),     # rojo suave
    (120, 255, 120),   # verde claro
]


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
    """Agrupa palabras por línea y ordena por posición real en la imagen."""
    grouped: Dict[Tuple[int, int, int], List[Dict[str, Any]]] = {}
    for entry in entries:
        grouped.setdefault(entry["line_id"], []).append(entry)

    lines: List[List[Dict[str, Any]]] = []
    for _, line_entries in grouped.items():
        line_entries.sort(key=lambda e: e["left"])
        lines.append(line_entries)

    # Tesseract a veces ordena raro los bloques; mejor ordenar por coordenadas.
    def line_sort_key(line: List[Dict[str, Any]]) -> Tuple[int, int]:
        y = min(e["top"] for e in line)
        x = min(e["left"] for e in line)
        return y, x

    lines.sort(key=line_sort_key)

    for line_index, line_entries in enumerate(lines):
        for entry in line_entries:
            entry["line_index"] = line_index

    return lines


def flatten_line_groups(line_groups: List[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    flat: List[Dict[str, Any]] = []
    for line in line_groups:
        flat.extend(line)
    return flat


def token_overlap_score(target_tokens: List[str], window_tokens: List[str]) -> float:
    if not target_tokens or not window_tokens:
        return 0.0
    target_set = set(target_tokens)
    window_set = set(window_tokens)
    overlap = len(target_set & window_set)
    precision = overlap / max(len(window_set), 1)
    recall = overlap / max(len(target_set), 1)
    return 0.65 * recall + 0.35 * precision


def text_similarity_score(target_tokens: List[str], window_tokens: List[str]) -> float:
    target_joined = "".join(target_tokens)
    window_joined = "".join(window_tokens)
    if not target_joined or not window_joined:
        return 0.0
    return SequenceMatcher(None, target_joined, window_joined).ratio()


def candidate_window_score(target_tokens: List[str], window_tokens: List[str]) -> float:
    """Puntúa una ventana de palabras OCR contra un ingrediente dudoso.

    Se penaliza bastante coger palabras de más. Esto evita que, por ejemplo,
    para "Glycerin Hydrolyzed Pearl" se subraye también "Leaf Extract".
    """
    overlap = token_overlap_score(target_tokens, window_tokens)
    similarity = text_similarity_score(target_tokens, window_tokens)
    len_diff = abs(len(window_tokens) - len(target_tokens))
    length_penalty = min(0.28, 0.07 * len_diff)
    return 0.55 * similarity + 0.45 * overlap - length_penalty


def find_best_span_in_entries(
    entries: List[Dict[str, Any]],
    target_tokens: List[str],
) -> Optional[Tuple[int, int, float]]:
    if not entries or not target_tokens:
        return None

    max_extra_tokens = 3
    max_window_len = max(len(target_tokens) + max_extra_tokens, 4)
    best: Optional[Tuple[int, int, float]] = None

    for start in range(len(entries)):
        start_line = int(entries[start].get("line_index", 0))
        for end in range(start, min(len(entries), start + max_window_len)):
            end_line = int(entries[end].get("line_index", 0))

            # Un ingrediente puede saltar de línea, pero no debería ocupar media etiqueta.
            if end_line - start_line > 2:
                break

            window = entries[start : end + 1]
            window_tokens = [entry["norm"] for entry in window]
            score = candidate_window_score(target_tokens, window_tokens)

            # Bonus si la primera y última palabra coinciden muy bien.
            if window_tokens and target_tokens:
                if window_tokens[0] == target_tokens[0]:
                    score += 0.06
                if window_tokens[-1] == target_tokens[-1]:
                    score += 0.06

            if best is None or score > best[2]:
                best = (start, end, score)

    return best


def find_boxes_for_doubtful_ingredient(
    raw_ingredient: str,
    line_groups: List[List[Dict[str, Any]]],
    canonical_inci: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], float, str]:
    """Busca en las cajas OCR dónde aparece un ingrediente dudoso.

    Primero intenta localizar el texto crudo del OCR, porque es lo que realmente está
    escrito en la imagen. Si no llega a una calidad razonable, prueba con el INCI
    corregido para casos donde el OCR haya leído una palabra muy deformada.
    """
    flat_entries = flatten_line_groups(line_groups)
    attempts: List[Tuple[str, List[str]]] = []

    raw_tokens = tokens_from_text(raw_ingredient)
    if raw_tokens:
        attempts.append(("raw", raw_tokens))

    canonical_tokens = tokens_from_text(canonical_inci or "")
    if canonical_tokens and canonical_tokens != raw_tokens:
        attempts.append(("canonical", canonical_tokens))

    best_boxes: List[Dict[str, Any]] = []
    best_score = 0.0
    best_source = "none"

    for source, target_tokens in attempts:
        span = find_best_span_in_entries(flat_entries, target_tokens)
        if span is None:
            continue
        start, end, score = span
        if score > best_score:
            best_boxes = flat_entries[start : end + 1]
            best_score = score
            best_source = source

    # Umbral prudente: por debajo de esto es mejor no pintar algo engañoso.
    if best_score < 0.48:
        return [], best_score, best_source

    return best_boxes, best_score, best_source


def group_boxes_by_visual_line(boxes: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    grouped: Dict[int, List[Dict[str, Any]]] = {}
    for box in boxes:
        grouped.setdefault(int(box.get("line_index", 0)), []).append(box)

    lines = []
    for _, line_boxes in sorted(grouped.items(), key=lambda kv: kv[0]):
        line_boxes.sort(key=lambda box: box["left"])
        lines.append(line_boxes)
    return lines


def draw_label(image, x: int, y: int, label: str, color: Tuple[int, int, int]) -> None:
    """
    Dibuja el número del ingrediente dudoso dentro de un rectángulo fijo,
    bien visible y siempre pegado a la esquina superior izquierda del resaltado.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 1

    img_h, img_w = image.shape[:2]
    margin = 3

    text_size, baseline = cv2.getTextSize(label, font, font_scale, thickness)
    text_w, text_h = text_size

    badge_w = max(24, text_w + 12)
    badge_h = max(22, text_h + 10)

    # Intentar ponerlo justo encima del resaltado.
    label_x1 = int(x)
    label_y1 = int(y - badge_h - 2)

    # Si no cabe arriba, lo metemos dentro del resaltado.
    if label_y1 < margin:
        label_y1 = int(y + 2)

    # Evitar que se salga por los bordes de la imagen.
    label_x1 = max(margin, min(label_x1, img_w - badge_w - margin))
    label_y1 = max(margin, min(label_y1, img_h - badge_h - margin))

    label_x2 = label_x1 + badge_w
    label_y2 = label_y1 + badge_h

    # Rectángulo de color.
    cv2.rectangle(
        image,
        (label_x1, label_y1),
        (label_x2, label_y2),
        color,
        thickness=-1,
    )

    # Borde negro fino para que el cuadrado se vea bien sobre cualquier fondo.
    cv2.rectangle(
        image,
        (label_x1, label_y1),
        (label_x2, label_y2),
        (0, 0, 0),
        thickness=1,
    )

    # Número centrado.
    text_x = label_x1 + (badge_w - text_w) // 2
    text_y = label_y1 + (badge_h + text_h) // 2 - 3

    cv2.putText(
        image,
        label,
        (text_x, text_y),
        font,
        font_scale,
        (0, 0, 0),
        thickness,
        cv2.LINE_AA,
    )

def draw_highlight_for_boxes(
    image,
    boxes: List[Dict[str, Any]],
    label: str,
    color: Tuple[int, int, int],
) -> Tuple[int, int, int, int]:
    """Subraya un ingrediente dudoso sin tapar demasiado el texto.

    En vez de pintar un rectángulo gigante, pinta un fondo muy suave y una línea por
    cada línea real del texto. Esto se entiende mejor en ingredientes partidos por salto
    de línea.
    """
    if not boxes:
        raise ValueError("No hay cajas para resaltar")

    all_x1 = min(box["left"] for box in boxes)
    all_y1 = min(box["top"] for box in boxes)
    all_x2 = max(box["left"] + box["width"] for box in boxes)
    all_y2 = max(box["top"] + box["height"] for box in boxes)

    line_groups = group_boxes_by_visual_line(boxes)
    overlay = image.copy()

    for line_boxes in line_groups:
        x1 = min(box["left"] for box in line_boxes)
        y1 = min(box["top"] for box in line_boxes)
        x2 = max(box["left"] + box["width"] for box in line_boxes)
        y2 = max(box["top"] + box["height"] for box in line_boxes)

        pad_x = 5
        pad_y = 3
        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(image.shape[1] - 1, x2 + pad_x)
        y2 = min(image.shape[0] - 1, y2 + pad_y)

        # Fondo suave.
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, thickness=-1)

        # Subrayado principal.
        underline_y = min(image.shape[0] - 1, y2 + 3)
        cv2.line(image, (x1, underline_y), (x2, underline_y), color, thickness=5)
        cv2.line(image, (x1, underline_y + 1), (x2, underline_y + 1), color, thickness=2)

    cv2.addWeighted(overlay, 0.16, image, 0.84, 0, image)

    # Etiqueta pequeña solo con número para no llenar la imagen de texto.
    draw_label(image, all_x1, all_y1, label, color)

    return all_x1, all_y1, all_x2, all_y2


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
        color = HIGHLIGHT_COLORS_BGR[(idx - 1) % len(HIGHLIGHT_COLORS_BGR)]
        label = str(idx)
        boxes, match_score, match_source = find_boxes_for_doubtful_ingredient(
            raw_ingredient=item.get("raw", ""),
            canonical_inci=item.get("canonical_inci"),
            line_groups=line_groups,
        )

        if not boxes:
            matches.append(
                {
                    "index": idx,
                    "raw": item.get("raw"),
                    "canonical_inci": item.get("canonical_inci"),
                    "matched": False,
                    "match_score": round(match_score, 3),
                    "match_source": match_source,
                    "color_hex": bgr_to_hex(color),
                }
            )
            continue

        x1, y1, x2, y2 = draw_highlight_for_boxes(annotated, boxes, label, color)
        matches.append(
            {
                "index": idx,
                "raw": item.get("raw"),
                "canonical_inci": item.get("canonical_inci"),
                "matched": True,
                "match_score": round(match_score, 3),
                "match_source": match_source,
                "color_hex": bgr_to_hex(color),
                "label": label,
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
        "--psm",
        type=int,
        default=None,
        help="Fuerza un modo PSM concreto de Tesseract, por ejemplo: --psm 6 o --psm 11.",
    )
    parser.add_argument(
        "--try-extra-psm",
        action="store_true",
        help="Prueba también PSM 4 y PSM 12, útil para comparar resultados en imágenes difíciles.",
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
        tesseract_configs = build_tesseract_configs(
            psm=args.psm,
            try_extra_psm=args.try_extra_psm,
        )

        ocr_result = extract_text_from_image(
            image_path=args.image,
            lang=args.lang,
            tesseract_cmd=args.tesseract_cmd,
            debug=args.debug,
            tesseract_configs=tesseract_configs,
        )

        final_result: Dict[str, Any] = {
            "ocr": strip_private_ocr_fields(ocr_result),
        }

        print("\nTexto OCR detectado:")
        print("-" * 80)
        print(ocr_result["text"] or "[SIN TEXTO]")
        print("-" * 80)
        print(f"Mejor variante: {ocr_result['best_variant']} | {ocr_result['best_config']}")
        print(f"Score OCR: {ocr_result.get('raw_score', ocr_result['score'])} | Penalización orden: {ocr_result.get('stability_penalty', 0.0)} | Selección: {ocr_result['score']}")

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
