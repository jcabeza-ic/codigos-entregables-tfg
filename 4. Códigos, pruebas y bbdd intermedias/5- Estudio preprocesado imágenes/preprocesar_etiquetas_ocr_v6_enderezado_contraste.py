#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Preprocesado rápido para etiquetas orientado a Tesseract.
Versión v6: polaridad texto/fondo, contraste adaptativo texto-fondo,
enderezado automático más agresivo y compensación suave de desenfoque.

Objetivos principales:
- Si el texto es claro sobre fondo oscuro, invertir primero.
- Estimar niveles reales de tinta y fondo para separar mejor ambos.
- Si la imagen viene "lavada" o con texto muy clarito, aplicar refuerzo extra de contraste.
- Si la imagen está algo borrosa, aplicar nitidez adaptativa suave.
- Enderezar líneas a horizontal de forma automática en el modo rígido rápido.
- No usar morfología agresiva que destruya comas y puntos.

Uso rápido recomendado:
  python preprocesar_etiquetas_ocr_v6_enderezado_contraste.py fotos/ -o salidas --rigid-comma-safe

Uso con selección OCR:
  python preprocesar_etiquetas_ocr_v6_enderezado_contraste.py fotos/ -o salidas --best --deskew
"""

from __future__ import annotations

import argparse
import csv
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

try:
    cv2.setNumThreads(1)
except Exception:
    pass

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

INGREDIENT_WORDS = set(
    """
    ingredients ingredient ingredientes aqua water glycerin glycerine sodium alcohol alcohol-denat denat
    dimethicone parfum fragrance glycol propylene butylene dipropylene caprylyl benzyl benzoate
    acid citric citrate chloride sulfate sulphate laureth lauryl cocamidopropyl betaine coco
    glucoside cetyl cetearyl stearyl glyceryl carbomer phenoxyethanol ethylhexylglycerin
    linalool limonene citronellol geraniol tocopherol salicylate hyaluronate panthenol
    extract oil hydrogen peroxide silica sorbitol fluoride menthol hydroxypropyl guar
    polyquaternium disodium tetrasodium edta ci oxide titanium nylon wax urea allantoin
    butane propane isobutane cyclopentasiloxane cyclomethicone petrolatum paraffinum chloride
    hydroxide palmitate stearate olea europaea aloe barbadenis camomilla chamomilla
    """.split()
)

OK_CHARS_RE = re.compile(r"[^A-Za-z0-9 ,.;:/()\[\]{}+\-&%'°•\n]")
WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9-]{1,}")
DEFAULT_WHITELIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 ,.;:/()[]{}+-&%'°•-"


@dataclass
class Candidate:
    name: str
    image: np.ndarray
    score: float = 0.0
    words: int = 0
    chars: int = 0
    hits: int = 0
    commas: int = 0
    seps: int = 0
    comma_density: float = 0.0
    preview: str = ""


@dataclass
class PolarityInfo:
    light_text: bool
    confidence: float
    light_score: float
    dark_score: float
    mean_luma: float


def read_image(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"No se pudo abrir la imagen: {path}")
    return img


def write_image(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix if path.suffix else ".png"
    ok, buf = cv2.imencode(suffix, img)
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
            if p.name.endswith("_pre.png") or "_candidatas" in str(p):
                continue
            yield p


def to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()


def resize_for_ocr(img: np.ndarray, target_h: int = 900, max_w: int = 3600, max_scale: float = 6.0) -> np.ndarray:
    h, w = img.shape[:2]
    if h <= 0 or w <= 0:
        return img.copy()
    scale = min(target_h / h, max_w / w, max_scale)
    scale = max(1.0, scale)
    if scale <= 1.01:
        return img.copy()
    return cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_CUBIC)


def clahe(gray: np.ndarray, clip: float = 1.6, tile: int = 8) -> np.ndarray:
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(gray)


def ensure_light_background(img: np.ndarray) -> np.ndarray:
    gray = to_gray(img)
    if float(np.mean(gray)) < 105:
        return 255 - img
    return img


def detect_text_polarity(img: np.ndarray) -> PolarityInfo:
    color = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    luma = cv2.cvtColor(color, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    if luma.size == 0:
        return PolarityInfo(False, 0.0, 0.0, 0.0, 0.0)

    sigma = max(7, min(luma.shape[:2]) // 8)
    bg = cv2.GaussianBlur(luma, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma), borderType=cv2.BORDER_REPLICATE)
    residual = luma - bg

    gx = cv2.Sobel(luma, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(luma, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)
    edge_mask = grad > np.percentile(grad, 65)

    def robust_top_mean(values: np.ndarray) -> float:
        if values.size < 20:
            return 0.0
        q = np.percentile(values, 80)
        top = values[values >= q]
        return float(np.mean(top)) if top.size else 0.0

    light_score = robust_top_mean(np.maximum(residual, 0)[edge_mask])
    dark_score = robust_top_mean(np.maximum(-residual, 0)[edge_mask])
    mean_luma = float(np.mean(luma))

    light_text = (light_score > dark_score * 1.22 and light_score - dark_score > 8)
    if not light_text and mean_luma < 125:
        light_text = light_score > dark_score * 1.05 and light_score - dark_score > 5

    confidence = abs(light_score - dark_score) / max(light_score, dark_score, 1.0)
    return PolarityInfo(light_text, confidence, light_score, dark_score, mean_luma)


def resolve_text_polarity(img: np.ndarray) -> Tuple[np.ndarray, PolarityInfo]:
    info = detect_text_polarity(img)
    if info.light_text:
        return (255 - img).astype(np.uint8), info
    if info.confidence < 0.12 and float(np.mean(to_gray(img))) < 105:
        info = PolarityInfo(True, info.confidence, info.light_score, info.dark_score, info.mean_luma)
        return (255 - img).astype(np.uint8), info
    return img.copy(), info


def estimate_text_bg_levels(gray: np.ndarray) -> Tuple[float, float, float, float]:
    gray = gray.astype(np.uint8)
    sigma = max(9, min(gray.shape[:2]) // 8)
    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma), borderType=cv2.BORDER_REPLICATE)
    diff = bg.astype(np.float32) - gray.astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)

    text_thr = max(5.0, float(np.percentile(diff, 82)))
    text_mask = (diff > text_thr) & (grad >= np.percentile(grad, 50))
    if float(np.mean(text_mask)) < 0.003:
        text_mask = diff > max(3.0, float(np.percentile(diff, 88)))

    bg_mask = (diff < max(2.0, float(np.percentile(diff, 45)))) & (grad < np.percentile(grad, 65))

    if int(np.sum(text_mask)) > 30:
        text_level = float(np.percentile(gray[text_mask], 8))
    else:
        text_level = float(np.percentile(gray, 3))

    if int(np.sum(bg_mask)) > 30:
        bg_level = float(np.percentile(gray[bg_mask], 92))
    else:
        bg_level = float(np.percentile(gray, 96))

    if bg_level - text_level < 35:
        text_level = float(np.percentile(gray, 2))
        bg_level = float(np.percentile(gray, 98))

    return text_level, bg_level, float(np.mean(text_mask)), float(np.mean(bg_mask))


def contrast_by_estimated_text_bg(gray: np.ndarray, strength: float = 0.72, extra_boost: bool = False) -> np.ndarray:
    gray = gray.astype(np.uint8)
    text_level, bg_level, _, _ = estimate_text_bg_levels(gray)
    gap = bg_level - text_level
    low = max(0.0, text_level - 8.0)
    high = min(255.0, bg_level + 4.0)
    if high - low < 20:
        return gray.copy()
    leveled = np.clip((gray.astype(np.float32) - low) * 255.0 / (high - low), 0, 255).astype(np.uint8)

    # Si el contraste estimado es flojo, reforzamos más el fondo y la tinta.
    if extra_boost or gap < 68:
        leveled = local_contrast_push(leveled, amount=0.14 if gap >= 50 else 0.22)
        strength = max(strength, 0.84 if gap >= 50 else 0.92)

    if strength >= 0.999:
        return leveled
    return cv2.addWeighted(leveled, float(strength), gray, 1.0 - float(strength), 0).astype(np.uint8)


def illumination_normalise(gray: np.ndarray, clip: float = 1.6, sharpen: float = 0.45) -> np.ndarray:
    gray = gray.astype(np.uint8)
    sigma = min(34, max(12, min(gray.shape[:2]) // 9))
    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma), borderType=cv2.BORDER_REPLICATE)
    bg = np.maximum(bg, 18).astype(np.uint8)
    norm = cv2.divide(gray, bg, scale=255)
    norm = clahe(norm, clip=clip, tile=8)
    if sharpen > 0:
        blur = cv2.GaussianBlur(norm, (0, 0), sigmaX=0.75, sigmaY=0.75)
        norm = cv2.addWeighted(norm, 1.0 + sharpen, blur, -sharpen, 0)
    return np.clip(norm, 0, 255).astype(np.uint8)


def gamma_correct(gray: np.ndarray, gamma: float) -> np.ndarray:
    inv = 1.0 / max(0.05, gamma)
    table = np.array([(i / 255.0) ** inv * 255.0 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(gray.astype(np.uint8), table)


def unsharp(gray: np.ndarray, amount: float = 0.55, sigma: float = 0.85) -> np.ndarray:
    blur = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return np.clip(cv2.addWeighted(gray, 1.0 + amount, blur, -amount, 0), 0, 255).astype(np.uint8)


def local_contrast_push(gray: np.ndarray, amount: float = 0.12) -> np.ndarray:
    grayf = gray.astype(np.float32)
    blur = cv2.GaussianBlur(grayf, (0, 0), sigmaX=4.5, sigmaY=4.5)
    high = grayf - blur
    out = grayf + amount * high
    return np.clip(out, 0, 255).astype(np.uint8)


def blur_metric(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def adaptive_deblur(gray: np.ndarray) -> np.ndarray:
    """No recupera milagrosamente desenfoques fuertes, pero mejora borrosidad leve/media.
    Evita pasarse para no romper comas ni generar halos feos.
    """
    gray = gray.astype(np.uint8)
    lv = blur_metric(gray)
    if lv >= 180:
        return gray.copy()

    # Primero reducimos un poco ruido sin borrar bordes.
    smooth = cv2.bilateralFilter(gray, d=5, sigmaColor=18, sigmaSpace=18)

    if lv < 55:
        amount, sigma = 0.55, 0.95
    elif lv < 95:
        amount, sigma = 0.40, 0.85
    else:
        amount, sigma = 0.26, 0.75

    sharp = unsharp(smooth, amount=amount, sigma=sigma)
    # Pequeño refuerzo de detalle local.
    if lv < 90:
        sharp = local_contrast_push(sharp, amount=0.10)
    return sharp


def otsu(gray: np.ndarray) -> np.ndarray:
    return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def adaptive_gaussian(gray: np.ndarray, c: int = 7) -> np.ndarray:
    block = max(31, int(round(min(gray.shape[:2]) / 18)))
    block = min(block, (min(gray.shape[:2]) - 1) // 2 * 2 + 1)
    block = max(15, block)
    if block % 2 == 0:
        block += 1
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, c)


def sauvola_fast(gray: np.ndarray, k: float = 0.16, r: float = 128.0) -> np.ndarray:
    win = max(31, int(round(min(gray.shape[:2]) / 15)))
    win = min(win, (min(gray.shape[:2]) - 1) // 2 * 2 + 1)
    win = max(15, win)
    if win % 2 == 0:
        win += 1
    f = gray.astype(np.float32)
    mean = cv2.boxFilter(f, -1, (win, win), normalize=True, borderType=cv2.BORDER_REPLICATE)
    sq_mean = cv2.boxFilter(f * f, -1, (win, win), normalize=True, borderType=cv2.BORDER_REPLICATE)
    std = np.sqrt(np.maximum(sq_mean - mean * mean, 0))
    threshold = mean * (1.0 + k * (std / r - 1.0))
    return (f > threshold).astype(np.uint8) * 255


def binary_preserve_punctuation(binary: np.ndarray) -> np.ndarray:
    return ensure_light_background(binary.astype(np.uint8))


def best_bgr_channel(img: np.ndarray) -> Tuple[str, np.ndarray]:
    b, g, r = cv2.split(img)
    channels = [("B", b), ("G", g), ("R", r)]
    scores = []
    for _, ch in channels:
        p5, p95 = np.percentile(ch, [5, 95])
        scores.append(float(p95 - p5) + 0.15 * float(cv2.Laplacian(ch, cv2.CV_32F).var()))
    return channels[int(np.argmax(scores))]


def estimate_skew_angle(light_bg_binary: np.ndarray) -> float:
    bw = ensure_light_background(light_bg_binary)
    inv = 255 - to_gray(bw)
    h, w = inv.shape[:2]
    pad_y, pad_x = int(h * 0.03), int(w * 0.02)
    inv = inv[pad_y : h - pad_y or h, pad_x : w - pad_x or w]
    pts = cv2.findNonZero(inv)
    if pts is None or len(pts) < 80:
        return 0.0
    angle = float(cv2.minAreaRect(pts)[-1])
    if angle < -45:
        angle = 90 + angle
    elif angle > 45:
        angle = angle - 90
    return angle if abs(angle) <= 12 else 0.0


def estimate_skew_angle_hough(gray: np.ndarray) -> float:
    g = gray.astype(np.uint8)
    edges = cv2.Canny(g, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=70, minLineLength=max(30, g.shape[1] // 8), maxLineGap=18)
    if lines is None:
        return 0.0
    angles = []
    weights = []
    for line in lines[:, 0, :]:
        x1, y1, x2, y2 = map(float, line)
        dx = x2 - x1
        dy = y2 - y1
        if abs(dx) < 8:
            continue
        ang = np.degrees(np.arctan2(dy, dx))
        while ang <= -90:
            ang += 180
        while ang > 90:
            ang -= 180
        if abs(ang) <= 15:
            length = float(np.hypot(dx, dy))
            angles.append(ang)
            weights.append(length)
    if not angles:
        return 0.0
    return float(np.average(np.array(angles), weights=np.array(weights)))


def estimate_best_skew(gray: np.ndarray) -> float:
    seed = binary_preserve_punctuation(otsu(illumination_normalise(gray, clip=1.25, sharpen=0.15)))
    a1 = estimate_skew_angle(seed)
    a2 = estimate_skew_angle_hough(seed)

    if abs(a1) < 0.15 and abs(a2) < 0.15:
        return 0.0
    if abs(a1) > 0.15 and abs(a2) > 0.15 and abs(a1 - a2) <= 1.2:
        return float((a1 + a2) / 2.0)
    # Priorizamos Hough si detecta líneas largas/claras; si no, minAreaRect.
    return a2 if abs(a2) >= 0.15 else a1


def rotate_keep_size(img: np.ndarray, angle: float) -> np.ndarray:
    if abs(angle) < 0.18:
        return img
    h, w = img.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    border = 255 if img.ndim == 2 else (255, 255, 255)
    return cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def crop_light_border(img: np.ndarray, margin: int = 12) -> np.ndarray:
    gray = to_gray(ensure_light_background(img))
    mask = gray < 245
    if mask.sum() < 50:
        return img
    ys, xs = np.where(mask)
    y0, y1 = max(0, ys.min() - margin), min(img.shape[0], ys.max() + margin + 1)
    x0, x1 = max(0, xs.min() - margin), min(img.shape[1], xs.max() + margin + 1)
    return img[y0:y1, x0:x1]


def dedupe_candidates(candidates: Sequence[Candidate]) -> List[Candidate]:
    seen = set()
    out: List[Candidate] = []
    for cand in candidates:
        gray = to_gray(cand.image)
        small_h = max(1, int(round(80 * gray.shape[0] / max(gray.shape[1], 1))))
        small = cv2.resize(gray, (80, small_h), interpolation=cv2.INTER_AREA)
        key = (gray.shape, int(np.mean(gray)), int(np.std(gray)), hash(small.tobytes()))
        if key not in seen:
            seen.add(key)
            out.append(cand)
    return out


def rigid_comma_safe_preprocess(img: np.ndarray, target_h: int = 900, max_w: int = 3600, max_scale: float = 6.0, deskew: bool = True) -> np.ndarray:
    base = resize_for_ocr(img, target_h=target_h, max_w=max_w, max_scale=max_scale)
    base, _ = resolve_text_polarity(base)
    gray = to_gray(base)

    if deskew:
        angle = estimate_best_skew(gray)
        if abs(angle) >= 0.18:
            base = crop_light_border(rotate_keep_size(base, angle))
            gray = to_gray(base)

    text_level, bg_level, _, _ = estimate_text_bg_levels(gray)
    gap = bg_level - text_level
    low_contrast = gap < 72

    contrasted = contrast_by_estimated_text_bg(gray, strength=0.72, extra_boost=low_contrast)
    norm = illumination_normalise(gray, clip=1.25 if not low_contrast else 1.45, sharpen=0.18 if not low_contrast else 0.24)
    out = cv2.addWeighted(contrasted, 0.72 if not low_contrast else 0.78, norm, 0.28 if not low_contrast else 0.22, 0)

    if low_contrast:
        out = local_contrast_push(out, amount=0.08)

    out = adaptive_deblur(out)
    out = unsharp(out, amount=0.15, sigma=0.58)

    # Último empujón a fondo claro/tinta oscura si aún está demasiado lavado.
    text_level2, bg_level2, _, _ = estimate_text_bg_levels(out)
    if (bg_level2 - text_level2) < 75:
        out = contrast_by_estimated_text_bg(out, strength=0.90, extra_boost=True)
        out = adaptive_deblur(out)

    return np.clip(out, 0, 255).astype(np.uint8)


def make_candidates(img: np.ndarray, target_h: int, max_w: int, max_scale: float, deskew: bool = False, fast: bool = False) -> List[Candidate]:
    raw_resized = resize_for_ocr(img, target_h=target_h, max_w=max_w, max_scale=max_scale)
    base_color, polarity = resolve_text_polarity(raw_resized)
    gray = to_gray(base_color)
    lab = cv2.cvtColor(base_color, cv2.COLOR_BGR2LAB)
    ch_name, ch_img = best_bgr_channel(base_color)

    candidates: List[Candidate] = []
    candidates.append(Candidate("01_polarity_resolved_comma_safe" + ("_inverted" if polarity.light_text else ""), base_color))
    candidates.append(Candidate("02_text_bg_contrast_comma_safe", contrast_by_estimated_text_bg(gray, strength=0.72)))
    candidates.append(Candidate("02b_text_bg_contrast_deblur", adaptive_deblur(contrast_by_estimated_text_bg(gray, strength=0.80))))
    if not polarity.light_text and not fast:
        candidates.append(Candidate("00_raw_resized_safety", raw_resized))

    bases: List[Tuple[str, np.ndarray]] = [("gray", gray), ("labL", lab[:, :, 0]), (f"bgr_{ch_name}", ch_img)]

    for name, ch in bases:
        ch = ensure_light_background(ch)
        norm_soft = ensure_light_background(illumination_normalise(ch, clip=1.30, sharpen=0.20))
        norm_sharp = ensure_light_background(illumination_normalise(ch, clip=1.65, sharpen=0.42))
        contrast_soft = contrast_by_estimated_text_bg(ch, strength=0.68)
        contrast_deblur = adaptive_deblur(contrast_by_estimated_text_bg(ch, strength=0.82))
        candidates.append(Candidate(f"{name}_03_text_bg_contrast_comma_safe", contrast_soft))
        candidates.append(Candidate(f"{name}_03b_text_bg_contrast_deblur", contrast_deblur))
        candidates.append(Candidate(f"{name}_04_norm_soft_comma_safe", norm_soft))
        candidates.append(Candidate(f"{name}_05_norm_sharp_comma_safe", norm_sharp))
        candidates.append(Candidate(f"{name}_06_clahe_unsharp_comma_safe", unsharp(clahe(ch, clip=1.45), amount=0.34)))

        if not fast:
            candidates.append(Candidate(f"{name}_07_otsu_no_morph", binary_preserve_punctuation(otsu(norm_soft))))
            candidates.append(Candidate(f"{name}_08_adaptive_no_morph", binary_preserve_punctuation(adaptive_gaussian(norm_soft, c=7))))
            candidates.append(Candidate(f"{name}_09_sauvola_no_morph", binary_preserve_punctuation(sauvola_fast(norm_soft, k=0.16))))

    if not fast:
        for gamma in (0.85, 1.15):
            candidates.append(Candidate(f"gray_08_gamma_{gamma:.2f}_comma_safe", unsharp(gamma_correct(gray, gamma), amount=0.45)))

    if deskew:
        extra: List[Candidate] = []
        angle = estimate_best_skew(gray)
        if abs(angle) >= 0.18:
            for cand in candidates:
                extra.append(Candidate(f"{cand.name}_deskew_{angle:+.1f}", crop_light_border(rotate_keep_size(cand.image, angle))))
        candidates.extend(extra)

    return dedupe_candidates(candidates)


def foreground_ratio(img: np.ndarray) -> float:
    gray = to_gray(ensure_light_background(img))
    return float(np.mean(gray < 128))


def heuristic_score(img: np.ndarray) -> float:
    gray = to_gray(ensure_light_background(img))
    if gray.size == 0:
        return -1.0
    sample = gray[:: max(1, gray.shape[0] // 200), :: max(1, gray.shape[1] // 200)]
    unique = len(np.unique(sample))
    if unique <= 16:
        fg = foreground_ratio(gray)
        fg_score = 1.0 - min(abs(fg - 0.14) / 0.16, 1.0)
        edges = cv2.Canny(gray, 80, 180)
        edge_score = min(1.0, float(np.mean(edges > 0)) / 0.12)
        return 0.72 * fg_score + 0.28 * edge_score
    contrast = float(np.std(gray)) / 80.0
    edges = cv2.Canny(gray, 60, 160)
    edge_score = min(1.0, float(np.mean(edges > 0)) / 0.10)
    return 0.42 * min(1.0, contrast) + 0.58 * edge_score


def tesseract_available() -> bool:
    return shutil.which("tesseract") is not None


def safe_ocr_text(img: np.ndarray, lang: str, psm: int, timeout: int, whitelist: Optional[str] = None) -> str:
    if not tesseract_available():
        return ""
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        tmp = f.name
    try:
        write_image(Path(tmp), img)
        cmd = [
            "tesseract", tmp, "stdout", "--oem", "1", "--psm", str(int(psm)), "-l", lang,
            "-c", "preserve_interword_spaces=1", "-c", "user_defined_dpi=300",
        ]
        if whitelist:
            cmd.extend(["-c", f"tessedit_char_whitelist={whitelist}"])
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=max(1, timeout))
        return proc.stdout.strip()
    except Exception:
        return ""
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


def text_score(text: str, comma_critical: bool = True) -> Tuple[float, int, int, int, int, int, float, str]:
    text = text or ""
    words_list = WORD_RE.findall(text)
    words = len(words_list)
    chars = sum(ch.isalnum() for ch in text)
    hits = sum(1 for w in words_list if w.lower().strip("-") in INGREDIENT_WORDS)
    commas = text.count(",")
    seps = sum(text.count(c) for c in ",;•·")
    comma_density = commas / max(1, words)

    if not text:
        return 0.0, 0, 0, 0, 0, 0, 0.0, ""

    alpha_ratio = sum(ch.isalpha() for ch in text) / max(1, len(text))
    bad_ratio = len(OK_CHARS_RE.findall(text)) / max(1, len(text))
    header_bonus = 1.0 if re.search(r"ingred|aqua|water", text, flags=re.I) else 0.0

    base = 100.0 * (
        0.24 * min(1.0, chars / 430.0)
        + 0.22 * min(1.0, words / 70.0)
        + 0.34 * min(1.0, hits / 24.0)
        + 0.10 * header_bonus
    )

    if comma_critical:
        expected = max(1.0, min(28.0, words / 2.8))
        comma_part = min(1.0, commas / expected)
        sep_part = min(1.0, seps / expected)
        punct_score = 100.0 * (0.22 * comma_part + 0.06 * sep_part)
        score = base + punct_score
        if words >= 12 and chars >= 80 and seps == 0:
            score *= 0.55
        elif words >= 16 and chars >= 120 and commas == 0:
            score *= 0.78
        if comma_density > 0.75 and words < 45:
            score *= 0.75
    else:
        score = base

    if alpha_ratio < 0.45:
        score *= 0.62
    score *= max(0.50, 1.0 - bad_ratio)

    preview = re.sub(r"\s+", " ", text).strip()[:260]
    return score, words, chars, hits, commas, seps, comma_density, preview


def score_candidate_with_ocr(cand: Candidate, lang: str, psm_values: Sequence[int], timeout: int, comma_critical: bool, use_whitelist: bool) -> Candidate:
    hs = heuristic_score(cand.image)
    if hs < 0.025:
        return Candidate(cand.name, cand.image, 0.0)
    if "no_morph" in cand.name:
        fg = foreground_ratio(cand.image)
        if fg < 0.004 or fg > 0.48:
            return Candidate(cand.name, cand.image, 0.0)

    best = Candidate(cand.name, cand.image, 0.0)
    whitelist = DEFAULT_WHITELIST if use_whitelist else None
    for psm in psm_values:
        txt = safe_ocr_text(cand.image, lang=lang, psm=psm, timeout=timeout, whitelist=whitelist)
        score, words, chars, hits, commas, seps, density, preview = text_score(txt, comma_critical=comma_critical)
        if score > best.score:
            best = Candidate(cand.name, cand.image, score, words, chars, hits, commas, seps, density, preview)
    return best


def clearly_better_for_commas(best: Candidate, base: Candidate, min_gain: float, comma_critical: bool) -> bool:
    if best.name == base.name:
        return True
    if best.score >= base.score * (1.0 + min_gain):
        return True
    if comma_critical:
        enough_text = best.chars >= max(60, base.chars * 0.82) and best.words >= max(8, int(base.words * 0.78))
        lexicon_ok = best.hits >= max(0, base.hits - 2)
        if enough_text and lexicon_ok and best.commas >= base.commas + 2:
            return True
        if base.commas == 0 and best.commas >= 2 and best.chars >= base.chars * 0.70:
            return True
    if best.hits >= base.hits + 3 and best.chars >= base.chars * 0.90 and best.commas >= max(0, base.commas - 1):
        return True
    if best.chars >= base.chars + 90 and best.hits >= base.hits and best.commas >= max(0, base.commas - 1):
        return True
    return False


def select_best_candidate(candidates: Sequence[Candidate], use_ocr: bool, lang: str, psm_values: Sequence[int], timeout: int, min_gain: float, comma_critical: bool, use_whitelist: bool) -> Candidate:
    if not use_ocr:
        preferred = [c for c in candidates if "text_bg_contrast" in c.name or "norm_sharp_comma_safe" in c.name or c.name.startswith("01_")]
        scored = [Candidate(c.name, c.image, heuristic_score(c.image)) for c in (preferred or candidates)]
        return max(scored, key=lambda c: c.score)

    scored = [
        score_candidate_with_ocr(c, lang=lang, psm_values=psm_values, timeout=timeout, comma_critical=comma_critical, use_whitelist=use_whitelist)
        for c in candidates
    ]
    base = scored[0]
    best = max(scored, key=lambda c: c.score)
    return best if clearly_better_for_commas(best, base, min_gain=min_gain, comma_critical=comma_critical) else base


def safe_stem(path: Path) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", path.stem).strip("_")
    return stem or "imagen"


def process_one(path: Path, out_dir: Path, save_all: bool, args: argparse.Namespace) -> dict:
    img = read_image(path)
    stem = safe_stem(path)
    best_path = out_dir / f"{stem}_pre.png"

    if args.rigid_comma_safe or not (args.best and not args.no_ocr_select):
        out = rigid_comma_safe_preprocess(img, target_h=args.target_h, max_w=args.max_w, max_scale=args.max_scale, deskew=not args.no_deskew)
        write_image(best_path, out)
        best = Candidate("rigid_comma_safe_v6", out, heuristic_score(out))
        return {
            "archivo": str(path),
            "salida": str(best_path),
            "candidata": best.name,
            "score": f"{best.score:.2f}",
            "palabras": best.words,
            "caracteres": best.chars,
            "hits_ingredientes": best.hits,
            "comas": best.commas,
            "separadores": best.seps,
            "densidad_comas": f"{best.comma_density:.3f}",
            "muestra_ocr": best.preview,
        }

    candidates = make_candidates(img, target_h=args.target_h, max_w=args.max_w, max_scale=args.max_scale, deskew=args.deskew and not args.no_deskew, fast=args.fast_candidates)
    use_ocr = args.best and not args.no_ocr_select and tesseract_available()
    best = select_best_candidate(candidates, use_ocr=use_ocr, lang=args.lang, psm_values=args.psm_values, timeout=args.timeout, min_gain=args.min_gain, comma_critical=not args.no_comma_critical, use_whitelist=args.whitelist_select)

    write_image(best_path, best.image)
    if save_all:
        cand_dir = out_dir / f"{stem}_candidatas"
        for cand in candidates:
            write_image(cand_dir / f"{stem}_{cand.name}.png", cand.image)

    return {
        "archivo": str(path),
        "salida": str(best_path),
        "candidata": best.name,
        "score": f"{best.score:.2f}",
        "palabras": best.words,
        "caracteres": best.chars,
        "hits_ingredientes": best.hits,
        "comas": best.commas,
        "separadores": best.seps,
        "densidad_comas": f"{best.comma_density:.3f}",
        "muestra_ocr": best.preview,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocesa fotos de etiquetas para Tesseract, priorizando comas, contraste, nitidez y enderezado.")
    parser.add_argument("input", type=Path, help="Imagen o carpeta de imágenes")
    parser.add_argument("-o", "--output", type=Path, default=Path("preprocesadas"), help="Carpeta de salida")
    parser.add_argument("--all", action="store_true", help="Guarda todas las candidatas generadas")
    parser.add_argument("--best", action="store_true", help="Usa Tesseract para elegir la mejor candidata")
    parser.add_argument("--no-ocr-select", action="store_true", help="Selecciona sin OCR, solo por heurística visual")
    parser.add_argument("--lang", default="eng", help="Idioma de Tesseract; por ejemplo eng o spa+eng")
    parser.add_argument("--psm", default="6", help="PSM que se prueban al seleccionar; recomendado: 6 o 6,11")
    parser.add_argument("--timeout", type=int, default=4, help="Segundos máximos por candidata/PSM")
    parser.add_argument("--target-h", type=int, default=900, help="Altura objetivo tras reescalar")
    parser.add_argument("--max-w", type=int, default=3600, help="Anchura máxima tras reescalar")
    parser.add_argument("--max-scale", type=float, default=6.0, help="Escala máxima de ampliación")
    parser.add_argument("--deskew", action="store_true", help="Añade candidatas enderezadas en modo --best")
    parser.add_argument("--no-deskew", action="store_true", help="Desactiva el enderezado automático del modo rápido")
    parser.add_argument("--fast-candidates", action="store_true", help="Genera menos candidatas; más rápido")
    parser.add_argument("--rigid-comma-safe", action="store_true", help="Fuerza cadena fija rápida pensada para conservar comas")
    parser.add_argument("--min-gain", type=float, default=0.025, help="Mejora mínima para sustituir la original")
    parser.add_argument("--no-comma-critical", action="store_true", help="Desactiva la prioridad especial de comas")
    parser.add_argument("--whitelist-select", action="store_true", help="Usa whitelist de caracteres al elegir con Tesseract")
    args = parser.parse_args(argv)
    try:
        args.psm_values = [int(x.strip()) for x in str(args.psm).split(",") if x.strip()]
    except ValueError:
        parser.error("--psm debe ser una lista de números separada por comas, por ejemplo 6,11")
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
        print("Aviso: no encuentro Tesseract; usaré heurística visual.", file=sys.stderr)

    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in paths:
        try:
            row = process_one(path, args.output, args.all, args)
            rows.append(row)
            print(f"OK  {path.name} -> {Path(row['salida']).name} [{row['candidata']}] score={row['score']} comas={row['comas']} chars={row['caracteres']}")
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
