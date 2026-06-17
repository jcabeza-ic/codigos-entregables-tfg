#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Preprocesado OpenCV robusto para OCR con Tesseract en etiquetas de ingredientes.

Objetivo práctico:
- Recibir fotos feas de usuarios: borrosas, oscuras, con brillos, fondos de color,
  texto blanco sobre oscuro, texto oscuro sobre color, etiquetas curvas o torcidas.
- Producir una imagen *_pre.png lo más legible posible para Tesseract.
- Mantener comas y puntuación: evita operaciones morfológicas agresivas y premia
  explícitamente las candidatas OCR con más comas plausibles.

Uso recomendado:
  python preprocesar_etiquetas_ocr_v3_opencv.py foto.jpg -o salida --best --lang eng+spa
  python preprocesar_etiquetas_ocr_v3_opencv.py carpeta/ -o salida --best --all
  python preprocesar_etiquetas_ocr_v3_opencv.py carpeta/ -o salida --best --exhaustive --psm 6,7,11

Luego, OCR final sugerido:
  tesseract salida/foto_pre.png stdout --oem 1 --psm 6 -l eng+spa \
    -c preserve_interword_spaces=1 -c user_defined_dpi=300

Dependencias:
  pip install opencv-python numpy
  sudo apt install tesseract-ocr tesseract-ocr-eng tesseract-ocr-spa
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

# Léxico ligero solo para elegir la mejor imagen. No se usa para corregir texto.
INGREDIENT_WORDS = set(
    """
    ingredient ingredients ingredientes ingrediens ingrédients ingredienti ingrediente aqua water alcohol alcohol-denat denat
    sodium potassium calcium magnesium aluminum aluminium chlorohydrate chloride sulfate sulphate laureth lauryl
    cocamidopropyl betaine cocamide coco glucoside glycerin glycerine glycol propylene butylene dipropylene
    ethoxydiglycol glyceryl isostearate stearate cetyl cetearyl stearyl carbomer copolymer acrylates
    parfum perfume fragrance aroma linalool limonene citronellol geraniol coumarin eugenol benzyl benzoate
    citral cinnamal hexyl amyl salicylate hydroxide citric citrate acid lactic benzoic sorbic sorbate
    phenoxyethanol ethylhexylglycerin caprylyl tocopherol hyaluronate panthenol silica hydrated sorbitol
    fluoride menthol mentha piperita aloe extract oil flower leaf fruit juice powder dimethicone allantoin
    edta tetrasodium disodium trisodium ci colorant titanium dioxide petrolatum paraffinum isopropyl palmitate
    polyquaternium guar hydroxypropyl hydrolyzed protein xanthan cellulose saccharin cetylpyridinium
    methylchloroisothiazolinone methylisothiazolinone
    """.split()
)

WORD_RE = re.compile(r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ0-9'\-]{1,}")
BAD_CHARS_RE = re.compile(r"[^A-Za-zÀ-ÿ0-9 ,.;:/()\[\]{}+\-&%'°\n]")


@dataclass
class Candidate:
    name: str
    image: np.ndarray
    visual_score: float = 0.0
    ocr_score: float = 0.0
    words: int = 0
    chars: int = 0
    commas: int = 0
    hits: int = 0
    conf: float = 0.0
    preview: str = ""


# ---------------------------------------------------------------------------
# Entrada/salida compatible con rutas con caracteres raros en Windows/Linux
# ---------------------------------------------------------------------------

def read_image(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"No se pudo abrir la imagen: {path}")
    return img


def write_image(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix if path.suffix else ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise ValueError(f"No se pudo guardar la imagen: {path}")
    buf.tofile(str(path))


def iter_images(input_path: Path) -> Iterable[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() in IMAGE_EXTS:
            yield input_path
        return
    for p in sorted(input_path.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            yield p


def safe_stem(path: Path) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", path.stem).strip("_")
    return stem or "imagen"


# ---------------------------------------------------------------------------
# Utilidades de imagen
# ---------------------------------------------------------------------------

def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img.copy()
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def ensure_uint8(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img
    img = np.nan_to_num(img)
    return np.clip(img, 0, 255).astype(np.uint8)


def normalise_01_to_255(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    lo, hi = np.percentile(x, [1, 99])
    if hi <= lo + 1e-6:
        return np.zeros_like(x, dtype=np.uint8)
    y = (x - lo) * 255.0 / (hi - lo)
    return np.clip(y, 0, 255).astype(np.uint8)


def clahe(gray: np.ndarray, clip: float = 2.0, tile: int = 8) -> np.ndarray:
    return cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(int(tile), int(tile))).apply(ensure_uint8(gray))


def add_white_border(img: np.ndarray, px: int = 24) -> np.ndarray:
    value = 255 if img.ndim == 2 else (255, 255, 255)
    return cv2.copyMakeBorder(img, px, px, px, px, cv2.BORDER_CONSTANT, value=value)


def resize_for_ocr(img: np.ndarray, target_h: int = 980, max_w: int = 3800, max_scale: float = 6.5) -> np.ndarray:
    h, w = img.shape[:2]
    if h <= 0 or w <= 0:
        return img.copy()
    # En tiras muy anchas, la altura manda: si la letra es pequeña, hace falta escala.
    scale = target_h / float(h)
    scale = min(scale, max_w / float(w), max_scale)
    scale = max(1.0, scale)
    if scale <= 1.02:
        return img.copy()
    interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    return cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=interp)


def rotate_keep_size(img: np.ndarray, angle: float) -> np.ndarray:
    if abs(angle) < 0.20:
        return img.copy()
    h, w = img.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    border = 255 if img.ndim == 2 else (255, 255, 255)
    return cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def crop_border_by_content(img: np.ndarray, margin: int = 16) -> np.ndarray:
    gray = to_gray(img)
    # Marca todo lo que no sea casi blanco. Sirve para quitar bordes tras rotar.
    mask = gray < 248
    if int(mask.sum()) < 80:
        return img
    ys, xs = np.where(mask)
    y0, y1 = max(0, ys.min() - margin), min(img.shape[0], ys.max() + margin + 1)
    x0, x1 = max(0, xs.min() - margin), min(img.shape[1], xs.max() + margin + 1)
    return img[y0:y1, x0:x1]


# ---------------------------------------------------------------------------
# Detección de ROI y enderezado
# ---------------------------------------------------------------------------

def local_contrast_mask(bgr: np.ndarray) -> np.ndarray:
    """Máscara genérica de texto/alto contraste, válida para texto claro u oscuro."""
    gray = to_gray(bgr)
    h, w = gray.shape[:2]
    sigma = max(3, int(round(min(h, w) / 28)))
    blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)
    diff = cv2.absdiff(gray, blur)
    diff = clahe(diff, 2.0, 8)

    # Blackhat y tophat detectan texto oscuro sobre claro y claro sobre oscuro.
    kx = max(9, int(round(w / 70)))
    ky = max(3, int(round(h / 80)))
    if kx % 2 == 0:
        kx += 1
    if ky % 2 == 0:
        ky += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    sal = cv2.max(diff, cv2.max(blackhat, tophat))
    sal = clahe(sal, 2.0, 8)

    thr = max(18, int(np.percentile(sal, 86)))
    mask = (sal >= thr).astype(np.uint8) * 255
    # Dilata en horizontal para unir letras en palabras y líneas, pero sin usarlo como imagen OCR.
    dil_k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, w // 90), max(2, h // 170)))
    mask = cv2.dilate(mask, dil_k, iterations=1)
    return mask


def crop_probable_text_roi(bgr: np.ndarray, margin_ratio: float = 0.045) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Recorta de forma conservadora el rectángulo donde hay texto. Devuelve imagen y bbox."""
    h, w = bgr.shape[:2]
    mask = local_contrast_mask(bgr)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    area_img = h * w
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        area = bw * bh
        if area < area_img * 0.002:
            continue
        if bw < w * 0.08 and bh < h * 0.08:
            continue
        boxes.append((x, y, x + bw, y + bh, area))

    if not boxes:
        return bgr, (0, 0, w, h)

    # En vez de quedarnos con un contorno, hacemos la unión de los contornos plausibles.
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes)
    y1 = max(b[3] for b in boxes)

    mx = int(round(w * margin_ratio))
    my = int(round(h * margin_ratio))
    x0, y0 = max(0, x0 - mx), max(0, y0 - my)
    x1, y1 = min(w, x1 + mx), min(h, y1 + my)

    crop_w, crop_h = x1 - x0, y1 - y0
    # Si el recorte es absurdo o minúsculo, no se recorta.
    if crop_w < w * 0.35 or crop_h < h * 0.20:
        return bgr, (0, 0, w, h)
    return bgr[y0:y1, x0:x1], (x0, y0, x1, y1)


def estimate_skew_angle(bgr_or_gray: np.ndarray) -> float:
    """Ángulo mediano de líneas de texto. Positivo = hay que rotar en positivo."""
    gray = to_gray(bgr_or_gray)
    h, w = gray.shape[:2]
    if h < 40 or w < 80:
        return 0.0
    mask = local_contrast_mask(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    edges = cv2.Canny(mask, 50, 150)
    min_len = max(25, int(w * 0.12))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=max(20, w // 28), minLineLength=min_len, maxLineGap=max(6, w // 70))
    angles: List[float] = []
    if lines is not None:
        for line in lines[:, 0, :]:
            x1, y1, x2, y2 = map(float, line)
            dx, dy = x2 - x1, y2 - y1
            if abs(dx) < 1:
                continue
            angle = math.degrees(math.atan2(dy, dx))
            if -18 <= angle <= 18:
                length = math.hypot(dx, dy)
                repeat = max(1, int(length / max(20, w * 0.08)))
                angles.extend([angle] * repeat)
    if angles:
        # Para corregir, rotamos el negativo del ángulo detectado.
        return float(-np.median(angles))

    # Fallback con minAreaRect sobre puntos de alto contraste.
    pts = cv2.findNonZero(mask)
    if pts is None or len(pts) < 120:
        return 0.0
    angle = float(cv2.minAreaRect(pts)[-1])
    if angle < -45:
        angle = 90 + angle
    elif angle > 45:
        angle = angle - 90
    if abs(angle) > 12:
        return 0.0
    return -angle


# ---------------------------------------------------------------------------
# Canales, normalización y umbralización
# ---------------------------------------------------------------------------

def get_candidate_channels(bgr: np.ndarray, max_channels: int = 4) -> List[Tuple[str, np.ndarray]]:
    b, g, r = cv2.split(bgr)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    channels = [
        ("gray", gray),
        ("labL", lab[:, :, 0]),
        ("labA", cv2.normalize(lab[:, :, 1], None, 0, 255, cv2.NORM_MINMAX)),
        ("labB", cv2.normalize(lab[:, :, 2], None, 0, 255, cv2.NORM_MINMAX)),
        ("hsvV", hsv[:, :, 2]),
        ("hsvS", hsv[:, :, 1]),
        ("B", b),
        ("G", g),
        ("R", r),
    ]

    # Ordena por contraste local para no gastar OCR en canales inútiles.
    scored = []
    for name, ch in channels:
        ch8 = ensure_uint8(ch)
        lap = cv2.Laplacian(ch8, cv2.CV_32F).var()
        p10, p90 = np.percentile(ch8, [10, 90])
        scored.append((0.65 * lap + 0.35 * float(p90 - p10) ** 2, name, ch8))
    scored.sort(reverse=True, key=lambda x: x[0])

    keep = [("gray", gray), ("labL", lab[:, :, 0])]
    for _, name, ch in scored:
        if name not in {n for n, _ in keep}:
            keep.append((name, ch))
        if len(keep) >= max_channels:
            break
    return keep


def fast_large_blur(gray: np.ndarray, sigma: float, max_side: int = 520) -> np.ndarray:
    """Desenfoque de fondo rápido: baja resolución + Gaussian + reescala.

    Evita que el preprocesado se dispare en imágenes reescaladas grandes.
    Para corregir iluminación no necesitamos un fondo a resolución completa.
    """
    gray = ensure_uint8(gray)
    h, w = gray.shape[:2]
    max_dim = max(h, w)
    if max_dim <= max_side:
        return cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)
    scale = max_side / float(max_dim)
    small = cv2.resize(gray, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    sigma_s = max(2.0, float(sigma) * scale)
    bg_small = cv2.GaussianBlur(small, (0, 0), sigmaX=sigma_s, sigmaY=sigma_s, borderType=cv2.BORDER_REPLICATE)
    return cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_CUBIC)


def flatfield_divide(gray: np.ndarray) -> np.ndarray:
    gray = ensure_uint8(gray)
    h, w = gray.shape[:2]
    sigma = max(12, int(round(min(h, w) / 9)))
    bg = fast_large_blur(gray, sigma=sigma)
    bg = np.maximum(bg, 8).astype(np.uint8)
    out = cv2.divide(gray, bg, scale=255)
    return clahe(out, clip=2.0, tile=8)


def flatfield_subtract(gray: np.ndarray) -> np.ndarray:
    gray = ensure_uint8(gray)
    h, w = gray.shape[:2]
    sigma = max(10, int(round(min(h, w) / 11)))
    bg = fast_large_blur(gray, sigma=sigma)
    out = gray.astype(np.int16) - bg.astype(np.int16) + 128
    return clahe(np.clip(out, 0, 255).astype(np.uint8), clip=2.0, tile=8)


def single_scale_retinex(gray: np.ndarray) -> np.ndarray:
    gray = ensure_uint8(gray)
    h, w = gray.shape[:2]
    sigma = max(8, int(round(min(h, w) / 10)))
    f = gray.astype(np.float32) + 1.0
    blur = fast_large_blur(gray, sigma=sigma).astype(np.float32) + 1.0
    ret = np.log(f) - np.log(blur)
    return normalise_01_to_255(ret)


def unsharp(gray: np.ndarray, amount: float = 1.35, sigma: float = 0.85) -> np.ndarray:
    gray = ensure_uint8(gray)
    blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)
    out = cv2.addWeighted(gray, 1.0 + amount, blur, -amount, 0)
    return np.clip(out, 0, 255).astype(np.uint8)


def mild_denoise(gray: np.ndarray) -> np.ndarray:
    # Bilateral conserva bordes mejor que median/opening, y no suele borrar comas.
    return cv2.bilateralFilter(ensure_uint8(gray), d=5, sigmaColor=28, sigmaSpace=5)


def sauvola_fast(gray: np.ndarray, k: float = 0.22, r: float = 128.0) -> np.ndarray:
    gray = ensure_uint8(gray)
    h, w = gray.shape[:2]
    win = max(25, int(round(min(h, w) / 15)))
    win = min(win, (min(h, w) - 1) // 2 * 2 + 1)
    win = max(15, win)
    if win % 2 == 0:
        win += 1
    f = gray.astype(np.float32)
    mean = cv2.boxFilter(f, -1, (win, win), normalize=True, borderType=cv2.BORDER_REPLICATE)
    sq_mean = cv2.boxFilter(f * f, -1, (win, win), normalize=True, borderType=cv2.BORDER_REPLICATE)
    std = np.sqrt(np.maximum(sq_mean - mean * mean, 0))
    threshold = mean * (1.0 + k * (std / r - 1.0))
    return ((f > threshold).astype(np.uint8) * 255)


def adaptive_gaussian(gray: np.ndarray, c: int = 7) -> np.ndarray:
    gray = ensure_uint8(gray)
    h, w = gray.shape[:2]
    block = max(25, int(round(min(h, w) / 16)))
    block = min(block, (min(h, w) - 1) // 2 * 2 + 1)
    block = max(15, block)
    if block % 2 == 0:
        block += 1
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, c)


def otsu_binary(gray: np.ndarray) -> np.ndarray:
    gray = ensure_uint8(gray)
    return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def light_bg_score(gray: np.ndarray) -> float:
    gray = ensure_uint8(gray)
    # Queremos fondo claro y trazos oscuros. Las esquinas suelen ser fondo.
    h, w = gray.shape[:2]
    patches = np.concatenate([
        gray[: max(1, h // 8), : max(1, w // 8)].ravel(),
        gray[: max(1, h // 8), -max(1, w // 8) :].ravel(),
        gray[-max(1, h // 8) :, : max(1, w // 8)].ravel(),
        gray[-max(1, h // 8) :, -max(1, w // 8) :].ravel(),
    ])
    return float(np.median(patches) + 0.25 * np.mean(gray))


def orient_light_background(gray: np.ndarray) -> np.ndarray:
    gray = ensure_uint8(gray)
    inv = 255 - gray
    return gray if light_bg_score(gray) >= light_bg_score(inv) else inv


def protect_tiny_punctuation(binary: np.ndarray, source_gray: np.ndarray) -> np.ndarray:
    """Recupera trazos pequeños cercanos al texto sin borrar puntos ni comas.

    Versión rápida: no hace opening ni filtra componentes, porque eso puede matar comas.
    Solo añade píxeles muy oscuros de la fuente cuando están cerca de foreground ya detectado.
    """
    b = orient_light_background(binary)
    src = orient_light_background(source_gray)
    fg = (b < 128).astype(np.uint8) * 255
    near = cv2.dilate(fg, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)
    dark_thr = max(35, int(np.percentile(src, 14)))
    dark = (src < dark_thr).astype(np.uint8) * 255
    out = b.copy()
    out[(near > 0) & (dark > 0)] = 0
    return out


def make_binary_variants(gray: np.ndarray, prefix: str, heavy: bool = False) -> List[Candidate]:
    out: List[Candidate] = []
    for pol_name, g in [("dark", gray), ("light", 255 - gray)]:
        g = orient_light_background(g)
        otsu = protect_tiny_punctuation(otsu_binary(g), g)
        sauv = protect_tiny_punctuation(sauvola_fast(g, k=0.20), g)
        out.append(Candidate(f"{prefix}_{pol_name}_otsu", add_white_border(otsu, 24)))
        out.append(Candidate(f"{prefix}_{pol_name}_sauvola", add_white_border(sauv, 24)))
        if heavy:
            adap = protect_tiny_punctuation(adaptive_gaussian(g, c=7), g)
            out.append(Candidate(f"{prefix}_{pol_name}_adaptive", add_white_border(adap, 24)))
    return out


def generate_candidates(bgr: np.ndarray, args: argparse.Namespace) -> Tuple[List[Candidate], dict]:
    meta = {}
    work = bgr.copy()

    if args.crop_roi:
        cropped, bbox = crop_probable_text_roi(work)
        meta["roi_bbox"] = bbox
        work = cropped
    else:
        meta["roi_bbox"] = (0, 0, bgr.shape[1], bgr.shape[0])

    work = resize_for_ocr(work, target_h=args.target_h, max_w=args.max_w, max_scale=args.max_scale)

    if args.deskew:
        angle = estimate_skew_angle(work)
        meta["deskew_angle"] = f"{angle:.2f}"
        if abs(angle) >= 0.25:
            work = crop_border_by_content(rotate_keep_size(work, angle), margin=12)
    else:
        meta["deskew_angle"] = "0.00"

    candidates: List[Candidate] = []
    candidates.append(Candidate("00_colour_resized", add_white_border(work, 24)))

    gray0 = to_gray(work)
    base_soft = orient_light_background(unsharp(clahe(gray0, 1.7, 8), 0.85, 0.9))
    candidates.append(Candidate("01_gray_clahe_unsharp", add_white_border(base_soft, 24)))
    candidates.append(Candidate("02_gray_inverted_clahe_unsharp", add_white_border(orient_light_background(255 - base_soft), 24)))

    for ch_name, ch in get_candidate_channels(work, max_channels=args.max_channels):
        raw = ensure_uint8(ch)
        variants = [
            ("clahe", clahe(raw, 2.0, 8)),
            ("flatdiv", flatfield_divide(raw)),
            ("retinex", single_scale_retinex(raw)),
        ]
        if args.heavy:
            variants.append(("flatsub", flatfield_subtract(raw)))
        for vname, v in variants:
            v = mild_denoise(v)
            v = unsharp(v, amount=1.05, sigma=0.80)
            v_light = orient_light_background(v)
            candidates.append(Candidate(f"{ch_name}_{vname}_soft", add_white_border(v_light, 24)))
            # También la polaridad contraria; en etiquetas oscuras a veces gana.
            candidates.append(Candidate(f"{ch_name}_{vname}_soft_inv", add_white_border(orient_light_background(255 - v_light), 24)))
            candidates.extend(make_binary_variants(v, f"{ch_name}_{vname}", heavy=args.heavy))

    # Candidato de alto contraste sin binarizar: suele conservar comas mejor que los binarios.
    lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
    l, a, bb = cv2.split(lab)
    l2 = clahe(l, 2.2, 8)
    enhanced_bgr = cv2.cvtColor(cv2.merge([l2, a, bb]), cv2.COLOR_LAB2BGR)
    candidates.append(Candidate("99_colour_lab_clahe", add_white_border(enhanced_bgr, 24)))

    return dedupe_and_rank(candidates), meta


# ---------------------------------------------------------------------------
# Ranking visual y ranking con OCR
# ---------------------------------------------------------------------------

def foreground_ratio(img: np.ndarray) -> float:
    gray = orient_light_background(to_gray(img))
    return float(np.mean(gray < 145))


def component_score(gray: np.ndarray) -> float:
    gray = orient_light_background(gray)
    # Umbral laxo para contar letras/puntuación sin depender de binarización final.
    mask = (gray < max(150, int(np.percentile(gray, 40)))).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return 0.0
    h, w = gray.shape[:2]
    areas = stats[1:, cv2.CC_STAT_AREA]
    widths = stats[1:, cv2.CC_STAT_WIDTH]
    heights = stats[1:, cv2.CC_STAT_HEIGHT]
    valid = (areas >= 2) & (areas <= 0.02 * h * w) & (heights >= 2) & (widths >= 1)
    count = int(valid.sum())
    if count == 0:
        return 0.0
    # En etiquetas de ingredientes suele haber muchos componentes pequeños.
    return min(1.0, count / 450.0)


def visual_score(img: np.ndarray) -> float:
    gray = orient_light_background(to_gray(img))
    if gray.size == 0:
        return -1.0
    # Ranking visual en copia reducida: suficiente para elegir candidatos y mucho más rápido.
    h0, w0 = gray.shape[:2]
    max_dim = max(h0, w0)
    if max_dim > 520:
        scale = 520.0 / float(max_dim)
        gray = cv2.resize(gray, (max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))), interpolation=cv2.INTER_AREA)
    fg = foreground_ratio(gray)
    # Muy poco foreground = lavado; demasiado = empastado. 6-22% suele ir bien.
    fg_good = 1.0 - min(abs(fg - 0.13) / 0.16, 1.0)
    lap = cv2.Laplacian(gray, cv2.CV_32F).var()
    sharp = min(1.0, lap / 1200.0)
    p5, p95 = np.percentile(gray, [5, 95])
    contrast = min(1.0, float(p95 - p5) / 180.0)
    edges = cv2.Canny(gray, 70, 170)
    edge_score = min(1.0, float(np.mean(edges > 0)) / 0.16)
    comps = component_score(gray)
    return 0.27 * fg_good + 0.22 * sharp + 0.20 * contrast + 0.16 * edge_score + 0.15 * comps


def dedupe_and_rank(candidates: Sequence[Candidate]) -> List[Candidate]:
    seen = set()
    out: List[Candidate] = []
    for c in candidates:
        gray = to_gray(c.image)
        if gray.shape[0] < 20 or gray.shape[1] < 20:
            continue
        small_w = 96
        small_h = max(1, int(round(small_w * gray.shape[0] / max(1, gray.shape[1]))))
        small = cv2.resize(gray, (small_w, small_h), interpolation=cv2.INTER_AREA)
        key = (small.shape, int(np.mean(small) // 4), int(np.std(small) // 4), hash(small.tobytes()))
        if key in seen:
            continue
        seen.add(key)
        c.visual_score = visual_score(c.image)
        out.append(c)
    out.sort(key=lambda x: x.visual_score, reverse=True)
    return out


def tesseract_available() -> bool:
    return shutil.which("tesseract") is not None


def run_tesseract(img: np.ndarray, lang: str, psm: int, timeout: int, score_conf: bool = False) -> Tuple[str, float]:
    if not tesseract_available():
        return "", 0.0
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        tmp = f.name
    try:
        write_image(Path(tmp), img)
        base_cmd = [
            "tesseract", tmp, "stdout", "--oem", "1", "--psm", str(int(psm)), "-l", lang,
            "-c", "preserve_interword_spaces=1", "-c", "user_defined_dpi=300",
        ]
        txt_proc = subprocess.run(base_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=max(1, timeout))
        text = txt_proc.stdout.strip()

        # Confianza TSV opcional: mejora el ranking, pero duplica llamadas a Tesseract.
        # Por defecto se deja en 45.0 como valor neutro para priorizar texto, comas y léxico.
        conf = 45.0
        if score_conf:
            try:
                tsv_cmd = base_cmd + ["tsv"]
                tsv_proc = subprocess.run(tsv_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=max(1, timeout))
                vals = []
                for line in tsv_proc.stdout.splitlines()[1:]:
                    parts = line.split("\t")
                    if len(parts) >= 11:
                        try:
                            c = float(parts[10])
                            word = parts[11].strip() if len(parts) > 11 else ""
                            if c >= 0 and word:
                                vals.append(c)
                        except ValueError:
                            pass
                if vals:
                    vals = sorted(vals)
                    lo = int(len(vals) * 0.10)
                    hi = max(lo + 1, int(len(vals) * 0.90))
                    conf = float(np.mean(vals[lo:hi]))
            except Exception:
                conf = 45.0
        return text, conf
    except Exception:
        return "", 0.0
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


def score_text(text: str, conf: float) -> Tuple[float, int, int, int, int, str]:
    text = text or ""
    compact = re.sub(r"\s+", " ", text).strip()
    words = WORD_RE.findall(text)
    chars = sum(ch.isalnum() for ch in text)
    commas = text.count(",")
    semicolons = text.count(";")
    dots = text.count(".")
    hits = sum(1 for w in words if w.lower().strip("-'_") in INGREDIENT_WORDS)

    if not text:
        return 0.0, 0, 0, 0, 0, ""

    bad_ratio = len(BAD_CHARS_RE.findall(text)) / max(1, len(text))
    alpha_ratio = sum(ch.isalpha() for ch in text) / max(1, len(text))
    punctuation = commas + 0.45 * semicolons + 0.25 * dots
    comma_density = commas / max(1, len(words))
    header_bonus = 1.0 if re.search(r"ingred|aqua|water|alcohol|sodium", text, flags=re.I) else 0.0

    # Premios equilibrados. La coma cuenta mucho, pero no debe escoger una imagen basura llena de comas falsas.
    score = 100.0 * (
        0.20 * min(1.0, chars / 520.0) +
        0.17 * min(1.0, len(words) / 85.0) +
        0.23 * min(1.0, hits / 24.0) +
        0.16 * min(1.0, max(conf, 0.0) / 72.0) +
        0.16 * min(1.0, punctuation / 28.0) +
        0.08 * header_bonus
    )

    # En listas de ingredientes, una densidad de comas razonable es buena.
    if len(words) >= 12:
        if comma_density < 0.035:
            score *= 0.86
        elif 0.06 <= comma_density <= 0.28:
            score *= 1.05

    if alpha_ratio < 0.42:
        score *= 0.58
    score *= max(0.50, 1.0 - 1.7 * bad_ratio)

    return score, len(words), chars, commas, hits, compact[:360]


def choose_ocr_candidates(candidates: Sequence[Candidate], args: argparse.Namespace) -> List[Candidate]:
    if args.exhaustive:
        return list(candidates)

    chosen: List[Candidate] = []
    must_have_names = {"00_colour_resized", "01_gray_clahe_unsharp", "99_colour_lab_clahe"}
    for c in candidates:
        if c.name in must_have_names:
            chosen.append(c)

    # Mantén los mejores visuales y diversidad por familia.
    family_count = {}
    for c in candidates:
        fam = c.name.split("_")[0]
        if c in chosen:
            continue
        if family_count.get(fam, 0) >= 4:
            continue
        chosen.append(c)
        family_count[fam] = family_count.get(fam, 0) + 1
        if len(chosen) >= args.max_ocr_candidates:
            break
    return chosen


def score_candidate_with_ocr(c: Candidate, args: argparse.Namespace) -> Candidate:
    best = Candidate(c.name, c.image, visual_score=c.visual_score)
    for psm in args.psm_values:
        text, conf = run_tesseract(c.image, args.lang, psm, args.timeout, score_conf=args.score_conf)
        score, words, chars, commas, hits, preview = score_text(text, conf)
        # Ligero desempate visual para que no gane basura textual marginal.
        score += 4.0 * c.visual_score
        if score > best.ocr_score:
            best.ocr_score = score
            best.words = words
            best.chars = chars
            best.commas = commas
            best.hits = hits
            best.conf = conf
            best.preview = preview
    return best


def select_best(candidates: Sequence[Candidate], args: argparse.Namespace) -> Tuple[Candidate, List[Candidate]]:
    if not args.best or args.no_ocr_select or not tesseract_available():
        return candidates[0], list(candidates)

    subset = choose_ocr_candidates(candidates, args)
    scored = [score_candidate_with_ocr(c, args) for c in subset]
    scored.sort(key=lambda x: x.ocr_score, reverse=True)

    if not scored:
        return candidates[0], list(candidates)

    best = scored[0]
    # Salvaguarda: si Tesseract no lee casi nada, se usa la mejor visual.
    if best.chars < args.min_chars_accept and candidates:
        return candidates[0], scored
    return best, scored


# ---------------------------------------------------------------------------
# Salidas de depuración
# ---------------------------------------------------------------------------

def make_contact_sheet(candidates: Sequence[Candidate], out_path: Path, max_items: int = 24) -> None:
    thumbs = []
    for c in list(candidates)[:max_items]:
        img = c.image
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        h, w = img.shape[:2]
        tw = 360
        th = max(80, int(round(tw * h / max(1, w))))
        thumb = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        canvas = np.full((th + 52, tw, 3), 255, np.uint8)
        canvas[:th, :tw] = thumb
        label = f"{c.name[:38]}  v={c.visual_score:.2f} o={c.ocr_score:.1f} ,={c.commas}"
        cv2.putText(canvas, label, (8, th + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        if c.preview:
            cv2.putText(canvas, c.preview[:46], (8, th + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 0), 1, cv2.LINE_AA)
        thumbs.append(canvas)
    if not thumbs:
        return
    cols = 2
    rows = int(math.ceil(len(thumbs) / cols))
    cell_h = max(t.shape[0] for t in thumbs)
    cell_w = max(t.shape[1] for t in thumbs)
    sheet = np.full((rows * cell_h, cols * cell_w, 3), 245, np.uint8)
    for i, t in enumerate(thumbs):
        r, c = divmod(i, cols)
        sheet[r * cell_h : r * cell_h + t.shape[0], c * cell_w : c * cell_w + t.shape[1]] = t
    write_image(out_path, sheet)


def save_all_candidates(stem: str, candidates: Sequence[Candidate], scored: Sequence[Candidate], out_dir: Path) -> None:
    cand_dir = out_dir / f"{stem}_candidatas"
    score_by_name = {c.name: c for c in scored}
    for idx, c in enumerate(candidates):
        suffix = f"{idx:03d}_{c.name}.png"
        write_image(cand_dir / suffix, c.image)
    # CSV por imagen con ranking OCR/visual.
    rows = []
    for c in candidates:
        s = score_by_name.get(c.name, c)
        rows.append({
            "candidata": c.name,
            "visual_score": f"{c.visual_score:.4f}",
            "ocr_score": f"{s.ocr_score:.2f}",
            "conf": f"{s.conf:.1f}",
            "palabras": s.words,
            "caracteres": s.chars,
            "comas": s.commas,
            "hits_ingredientes": s.hits,
            "muestra_ocr": s.preview,
        })
    with (cand_dir / f"{stem}_ranking.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Proceso principal
# ---------------------------------------------------------------------------

def process_one(path: Path, out_dir: Path, args: argparse.Namespace) -> dict:
    img = read_image(path)
    candidates, meta = generate_candidates(img, args)
    best, scored = select_best(candidates, args)

    stem = safe_stem(path)
    best_path = out_dir / f"{stem}_pre.png"
    write_image(best_path, best.image)

    txt_path = ""
    if best.preview:
        txt_path_obj = out_dir / f"{stem}_ocr_muestra.txt"
        txt_path_obj.write_text(best.preview + "\n", encoding="utf-8")
        txt_path = str(txt_path_obj)

    if args.all:
        save_all_candidates(stem, candidates, scored, out_dir)
    if args.sheet:
        # Contact sheet con candidatos OCR puntuados primero y visuales después.
        score_names = {c.name for c in scored}
        ordered = list(scored) + [c for c in candidates if c.name not in score_names]
        make_contact_sheet(ordered, out_dir / f"{stem}_sheet.jpg", max_items=args.sheet_items)

    return {
        "archivo": str(path),
        "salida": str(best_path),
        "roi_bbox": meta.get("roi_bbox", ""),
        "deskew_angle": meta.get("deskew_angle", ""),
        "candidata": best.name,
        "visual_score": f"{best.visual_score:.4f}",
        "ocr_score": f"{best.ocr_score:.2f}",
        "conf": f"{best.conf:.1f}",
        "palabras": best.words,
        "caracteres": best.chars,
        "comas": best.commas,
        "hits_ingredientes": best.hits,
        "muestra_ocr": best.preview,
        "ocr_muestra_path": txt_path,
        "n_candidatas": len(candidates),
        "n_ocr_probadas": len(scored),
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Preprocesa fotos de etiquetas para OCR con Tesseract usando OpenCV.")
    p.add_argument("input", type=Path, help="Imagen o carpeta de imágenes")
    p.add_argument("-o", "--output", type=Path, default=Path("preprocesadas_v3"), help="Carpeta de salida")
    p.add_argument("--all", action="store_true", help="Guarda todas las candidatas y ranking por imagen")
    p.add_argument("--sheet", action="store_true", help="Guarda una hoja visual comparativa por imagen")
    p.add_argument("--sheet-items", type=int, default=24, help="Número máximo de candidatas en la hoja visual")
    p.add_argument("--best", action="store_true", help="Usa Tesseract para escoger la mejor candidata")
    p.add_argument("--no-ocr-select", action="store_true", help="Fuerza selección solo visual, aunque se use --best")
    p.add_argument("--exhaustive", action="store_true", help="Pasa OCR a todas las candidatas; más lento, más exhaustivo")
    p.add_argument("--max-ocr-candidates", type=int, default=8, help="Candidatas máximas que se evalúan con OCR si no usas --exhaustive")
    p.add_argument("--heavy", action="store_true", help="Genera más variantes OpenCV, más lento: añade flatsub y adaptive")
    p.add_argument("--max-channels", type=int, default=4, help="Número máximo de canales de color a probar; usa 6 con --heavy si quieres apurar")
    p.add_argument("--lang", default="eng+spa", help="Idiomas de Tesseract, por ejemplo eng, spa o eng+spa")
    p.add_argument("--psm", default="6,7", help="PSM a probar al elegir: 6 bloque, 7 línea, 11 texto disperso")
    p.add_argument("--score-conf", action="store_true", help="Calcula confianza TSV de Tesseract; mejora ranking pero es más lento")
    p.add_argument("--timeout", type=int, default=6, help="Segundos máximos por candidata/PSM")
    p.add_argument("--target-h", type=int, default=980, help="Altura objetivo tras recorte y reescalado")
    p.add_argument("--max-w", type=int, default=3800, help="Anchura máxima tras reescalado")
    p.add_argument("--max-scale", type=float, default=6.5, help="Escala máxima de ampliación")
    p.add_argument("--crop-roi", action=argparse.BooleanOptionalAction, default=True, help="Recorta automáticamente la zona de texto")
    p.add_argument("--deskew", action=argparse.BooleanOptionalAction, default=True, help="Endereza líneas de texto")
    p.add_argument("--min-chars-accept", type=int, default=18, help="Mínimo de caracteres OCR para aceptar la selección OCR")
    args = p.parse_args(argv)
    try:
        args.psm_values = [int(x.strip()) for x in str(args.psm).split(",") if x.strip()]
    except ValueError:
        p.error("--psm debe ser una lista de números separada por comas, por ejemplo 6,7,11")
    if not args.psm_values:
        args.psm_values = [6]
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    paths = list(iter_images(args.input))
    if not paths:
        print(f"No he encontrado imágenes en: {args.input}", file=sys.stderr)
        return 2
    if args.best and not tesseract_available():
        print("Aviso: no encuentro Tesseract; seleccionaré por heurística visual.", file=sys.stderr)

    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in paths:
        try:
            row = process_one(path, args.output, args)
            rows.append(row)
            print(
                f"OK {path.name} -> {Path(row['salida']).name} "
                f"[{row['candidata']}] score={row['ocr_score']} comas={row['comas']} chars={row['caracteres']}"
            )
        except Exception as exc:
            print(f"ERROR en {path}: {exc}", file=sys.stderr)

    if rows:
        report = args.output / "reporte_preprocesado.csv"
        with report.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nReporte: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
