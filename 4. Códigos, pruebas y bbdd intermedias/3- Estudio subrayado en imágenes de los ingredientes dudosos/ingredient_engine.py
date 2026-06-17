from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterable

try:
    from rapidfuzz import fuzz, process
except ImportError:  # pragma: no cover
    fuzz = None
    process = None


# Este archivo está pensado para vivir en:
# C:\Users\Pepe\Desktop\codigos TFG\4- recuperacion nombres buenos
# Por eso usamos la carpeta del propio script como base.
BASE_DIR = Path(__file__).resolve().parent
CATALOGUE_PATH = BASE_DIR / 'ingredient_catalogue.json'

# Umbrales iniciales. Se pueden ajustar tras probar con OCR real.
FUZZY_ACCEPT_THRESHOLD = 96.0
FUZZY_REVIEW_THRESHOLD = 85.0
AMBIGUITY_MARGIN = 4.0
MAX_SUGGESTIONS = 3

# Alias frecuentes que pueden aparecer en etiquetas pero no siempre como INCI canónico.
# La clave debe estar normalizada con normalise_text().
COMMON_ALIASES = {
    'AQUA WATER EAU': 'AQUA',
    'AQUA WATER': 'AQUA',
    'WATER AQUA EAU': 'AQUA',
    'WATER AQUA': 'AQUA',
    'WATER': 'AQUA',
    'EAU': 'AQUA',
    'FRAGRANCE': 'PARFUM',
    'PERFUME': 'PARFUM',
    'PARFUM FRAGRANCE': 'PARFUM',
}

# Cabeceras que marcan una lista INCI. Excluimos "active ingredients" porque suele ser
# texto comercial/funcional y no la lista completa de ingredientes.
INGREDIENT_HEADER_RE = re.compile(
    r'(?<!ACTIVE\s)\b(INGREDIENTS?|INGREDIENTES?|INGR[EÉ]DIENTS?|INGREDIENTI|INCI)\b\s*[:\-]?',
    flags=re.IGNORECASE,
)

# Palabras o frases típicas de texto fuera de la lista INCI. Sirven para cortar o descartar
# basura del OCR cuando el recorte manual se pasa un poco por abajo.
SECTION_STOP_RE = re.compile(
    r'\b('
    r'DERMATOL(?:O|Ó)GICAMENTE|DERMATOLOGICALLY|TESTADO|TESTED|ANIMALES|ANIMALS|'
    r'VER\s+FECHA|CADUCIDAD|EXPIRY|EXPIRATION|BEST\s+BEFORE|BATCH|LOTE|LOT|'
    r'MODO\s+DE\s+EMPLEO|DIRECTIONS?|HOW\s+TO\s+USE|PRECAUTIONS?|WARNINGS?|'
    r'EVITAR|AVOID|CONTACTO|CONTACT|OJOS|EYES|APLICAR|APPLY|USO\s+EXTERNO|EXTERNAL\s+USE|'
    r'WWW|HTTPS?|LABORATORIOS?|DISTRIBUIDO|FABRICADO|MADE\s+IN|RECYCLED|RECYCLABLE'
    r')\b',
    flags=re.IGNORECASE,
)

# Términos que, si aparecen solos en un candidato, casi seguro no son un ingrediente.
NON_INGREDIENT_SHORT_RE = re.compile(
    r'^(INGREDIENTS?|INGREDIENTES?|INCI|SOURCE|ORIGIN|FUNCTION|WARNING|DIRECTIONS?|ML|M|E)$',
    flags=re.IGNORECASE,
)


def normalise_text(value: Any) -> str:
    """
    Normaliza un nombre de ingrediente para compararlo contra el catálogo.

    La normalización debe ser compatible con la usada en build_catalogue.py.
    No intenta interpretar químicamente el nombre; solo lo deja en una forma comparable.
    """
    if value is None:
        return ''

    text = str(value).strip()
    text = unicodedata.normalize('NFKD', text)
    text = ''.join(char for char in text if not unicodedata.combining(char))
    text = text.replace('\u00a0', ' ')
    text = text.upper()
    text = re.sub(r'[^A-Z0-9]+', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def _ingredient_segment_score(segment: str) -> float:
    """Puntúa un segmento candidato a lista INCI sin necesitar el catálogo."""
    if not segment:
        return 0.0
    commas = segment.count(',')
    words = len(re.findall(r'[A-Za-z]{3,}', segment))
    inci_words = len(re.findall(
        r'\b(AQUA|WATER|GLYCERIN|GLYCERINE|SODIUM|POTASSIUM|ACID|ALCOHOL|OIL|EXTRACT|'
        r'GLYCOL|PARFUM|FRAGRANCE|CI\s*\d+|DIMETHICONE|TOCOPHEROL|LINALOOL|LIMONENE)\b',
        segment,
        flags=re.IGNORECASE,
    ))
    stop_hits = len(SECTION_STOP_RE.findall(segment))
    return commas * 8 + inci_words * 15 + min(words, 80) - stop_hits * 40


def _strip_after_section_stop(candidate: str) -> str:
    """
    Si dentro de un candidato aparece texto claramente ajeno a ingredientes,
    corta desde ahí. Ej.: "Linalool. Dermatológicamente testado" -> "Linalool".
    """
    match = SECTION_STOP_RE.search(candidate)
    if not match:
        return candidate

    prefix = candidate[:match.start()].strip(' \t\n\r:;,.-')
    # Solo conservamos el prefijo si parece que podía contener un ingrediente.
    if len(normalise_text(prefix)) >= 3:
        return prefix
    return ''


def is_obviously_non_ingredient(candidate: str) -> bool:
    """Filtro conservador para no resolver frases normales como si fueran ingredientes."""
    cleaned = candidate.strip()
    normalised = normalise_text(cleaned)
    if not normalised:
        return True

    if NON_INGREDIENT_SHORT_RE.match(cleaned):
        return True

    # Restos típicos del OCR: números sueltos, medidas, símbolos, etc.
    if normalised.isdigit():
        return True
    if re.fullmatch(r'\d+\s*(ML|G|OZ|M|L)', normalised):
        return True
    if len(normalised) <= 2:
        return True

    # Si contiene una frase de sección y no se ha podido cortar antes, se descarta.
    if SECTION_STOP_RE.search(cleaned):
        return True

    # Candidatos larguísimos sin separadores suelen ser frases pegadas por OCR, no nombres INCI.
    token_count = len(normalised.split())
    if token_count >= 12 and ',' not in cleaned and '/' not in cleaned and '(' not in cleaned:
        return True

    return False


def load_catalogue(path: Path | str = CATALOGUE_PATH) -> dict[str, dict[str, Any]]:
    """Carga ingredient_catalogue.json."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f'No encuentro el catálogo en: {path}\n'
            'Ejecuta primero build_catalogue.py para generar ingredient_catalogue.json.'
        )

    with path.open('r', encoding='utf-8') as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise TypeError('ingredient_catalogue.json debería ser un diccionario JSON.')

    return data


def clean_ocr_text(text: str) -> str:
    """Limpieza ligera del texto OCR completo antes de partir ingredientes."""
    text = text.replace('\u00a0', ' ')
    text = text.replace('，', ',')
    text = text.replace('；', ';')
    text = text.replace('•', ',')
    text = re.sub(r'\s+', ' ', text).strip()

    # Si aparecen varias cabeceras, elegimos el segmento más parecido a una lista INCI.
    # Esto evita empezar por "Active ingredients" o por texto comercial anterior.
    matches = list(INGREDIENT_HEADER_RE.finditer(text))
    if matches:
        segments: list[str] = []
        for i, match in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            segments.append(text[match.end():end].strip())
        text = max(segments, key=_ingredient_segment_score).strip()

    return text



def clean_candidate(candidate: str) -> str:
    """Limpia un candidato individual sin destruir nombres INCI largos."""
    candidate = candidate.strip()
    candidate = candidate.replace('\\', ' ')
    candidate = candidate.replace('|', ' ')
    candidate = re.sub(r'\b(INGREDIENTS?|INGREDIENTES?|INCI)\b\s*[:\-]?', '', candidate, flags=re.IGNORECASE)
    candidate = _strip_after_section_stop(candidate)
    candidate = re.sub(r'^[\s:;,\.\-]+', '', candidate)
    candidate = re.sub(r'[\s:;,\.\-]+$', '', candidate)

    # Quita concentraciones finales tipo "Prunus dulcis (100%)" -> "Prunus dulcis".
    candidate = re.sub(r'\s*\(\s*\d+(?:[\.,]\d+)?\s*%\s*\)\s*$', '', candidate)
    candidate = re.sub(r'\s+\d+(?:[\.,]\d+)?\s*%\s*$', '', candidate)

    candidate = re.sub(r'\s+', ' ', candidate).strip()
    return candidate



def split_ingredients(ocr_text: str) -> list[str]:
    """
    Parte una lista de ingredientes procedente de OCR.

    Reglas importantes:
    - Separa por coma y punto y coma.
    - No separa por comas numéricas: 1,2-HEXANEDIOL debe quedarse entero.
    - No separa dentro de paréntesis o corchetes.
    - No separa por / ni por +, porque forman parte de muchos nombres INCI oficiales.
    """
    text = clean_ocr_text(ocr_text)
    if not text:
        return []

    parts: list[str] = []
    current: list[str] = []
    depth_parentheses = 0
    depth_brackets = 0

    for index, char in enumerate(text):
        previous_char = text[index - 1] if index > 0 else ''
        next_char = text[index + 1] if index + 1 < len(text) else ''

        if char == '(':
            depth_parentheses += 1
            current.append(char)
            continue
        if char == ')' and depth_parentheses > 0:
            depth_parentheses -= 1
            current.append(char)
            continue
        if char == '[':
            depth_brackets += 1
            current.append(char)
            continue
        if char == ']' and depth_brackets > 0:
            depth_brackets -= 1
            current.append(char)
            continue

        is_separator = char in {',', ';', '.'}
        is_numeric_comma = char == ',' and previous_char.isdigit() and next_char.isdigit()
        is_numeric_dot = char == '.' and previous_char.isdigit() and next_char.isdigit()
        inside_group = depth_parentheses > 0 or depth_brackets > 0

        if is_separator and not is_numeric_comma and not is_numeric_dot and not inside_group:
            item = clean_candidate(''.join(current))
            if item and not is_obviously_non_ingredient(item):
                parts.append(item)
            current = []
        else:
            current.append(char)

    last_item = clean_candidate(''.join(current))
    if last_item and not is_obviously_non_ingredient(last_item):
        parts.append(last_item)

    # Quitamos duplicados conservando orden.
    seen = set()
    unique_parts = []
    for item in parts:
        key = normalise_text(item)
        if key and key not in seen:
            unique_parts.append(item)
            seen.add(key)

    return unique_parts


def _ocr_variants(normalised: str) -> list[tuple[str, str]]:
    """
    Genera variantes conservadoras para errores típicos de OCR.

    No sustituimos todo de forma agresiva. Solo probamos patrones que aparecen mucho:
    - T0COPHEROL -> TOCOPHEROL
    - GLYCERLN -> GLYCERIN
    - NIACINAMLDE -> NIACINAMIDE
    - SODLUM -> SODIUM
    """
    variants: list[tuple[str, str]] = [('normalised', normalised)]

    replacements = [
        ('zero_to_o', lambda s: s.replace('0', 'O')),
        ('final_ln_to_in', lambda s: re.sub(r'LN\b', 'IN', s)),
        ('lde_to_ide', lambda s: s.replace('LDE', 'IDE')),
        ('lum_to_ium', lambda s: s.replace('LUM', 'IUM')),
    ]

    seen = {normalised}
    queue = [normalised]

    # Aplicamos una y dos pasadas como máximo para combinar 0->O con algún patrón de L/I.
    for _ in range(2):
        new_items = []
        for base in queue:
            for label, func in replacements:
                candidate = func(base)
                if candidate and candidate not in seen:
                    variants.append((label, candidate))
                    seen.add(candidate)
                    new_items.append(candidate)
        queue = new_items

    return variants


def _catalogue_entry_to_suggestion(entry: dict[str, Any], score: float) -> dict[str, Any]:
    return {
        'canonical_inci': entry.get('canonical_inci'),
        'normalised_name': entry.get('normalised_name'),
        'score': round(float(score), 2),
        'has_cosing': bool(entry.get('has_cosing')),
        'has_regulatory': bool(entry.get('has_regulatory')),
        'functions': entry.get('functions', [])[:8],
        'annexes': entry.get('annexes', []),
    }


def _is_ambiguous(matches: list[tuple[str, float, int]], margin: float = AMBIGUITY_MARGIN) -> bool:
    if len(matches) < 2:
        return False
    return float(matches[0][1]) - float(matches[1][1]) < margin


def _thresholds_for_name(normalised: str) -> tuple[float, float]:
    """Umbrales algo más estrictos para nombres muy cortos o CI."""
    if len(normalised) <= 4 or re.match(r'^CI\s+\d+$', normalised):
        return 98.0, 94.0
    return FUZZY_ACCEPT_THRESHOLD, FUZZY_REVIEW_THRESHOLD


def resolve_ingredient(
    raw_ingredient: str,
    catalogue: dict[str, dict[str, Any]],
    *,
    max_suggestions: int = MAX_SUGGESTIONS,
) -> dict[str, Any]:
    """
    Resuelve un ingrediente OCR contra ingredient_catalogue.json.

    Devuelve siempre un dict estable con:
    - raw
    - canonical_inci
    - confidence
    - match_type
    - needs_review
    - suggestions
    """
    cleaned = clean_candidate(raw_ingredient)
    normalised = normalise_text(cleaned)

    base_response = {
        'raw': raw_ingredient,
        'cleaned': cleaned,
        'normalised': normalised,
        'canonical_inci': None,
        'confidence': 0.0,
        'match_type': 'unresolved',
        'needs_review': True,
        'suggestions': [],
    }

    if not normalised or is_obviously_non_ingredient(cleaned):
        return base_response

    # 1. Alias frecuente.
    alias_target = COMMON_ALIASES.get(normalised)
    if alias_target:
        alias_norm = normalise_text(alias_target)
        if alias_norm in catalogue:
            entry = catalogue[alias_norm]
            return {
                **base_response,
                'canonical_inci': entry.get('canonical_inci'),
                'normalised_name': alias_norm,
                'confidence': 100.0,
                'match_type': 'alias',
                'needs_review': False,
                'suggestions': [],
            }

    # 2. Match exacto normalizado y variantes OCR exactas.
    for variant_label, variant in _ocr_variants(normalised):
        if variant in catalogue:
            entry = catalogue[variant]
            return {
                **base_response,
                'canonical_inci': entry.get('canonical_inci'),
                'normalised_name': variant,
                'confidence': 100.0 if variant_label == 'normalised' else 98.0,
                'match_type': 'exact' if variant_label == 'normalised' else f'ocr_exact:{variant_label}',
                'needs_review': False,
                'suggestions': [],
            }

    if process is None or fuzz is None:
        raise RuntimeError(
            'Falta la librería rapidfuzz. Instálala con:\n\n'
            '    pip install rapidfuzz\n'
        )

    # 3. Fuzzy matching. Probamos también variantes OCR y nos quedamos con el mejor resultado.
    choices = list(catalogue.keys())
    best_matches: list[tuple[str, float, int]] = []
    best_variant_label = 'normalised'

    for variant_label, variant in _ocr_variants(normalised):
        matches = process.extract(
            variant,
            choices,
            scorer=fuzz.WRatio,
            limit=max_suggestions,
        )
        if not matches:
            continue
        if not best_matches or float(matches[0][1]) > float(best_matches[0][1]):
            best_matches = matches
            best_variant_label = variant_label

    if not best_matches:
        return base_response

    accept_threshold, review_threshold = _thresholds_for_name(normalised)
    best_name, best_score, _ = best_matches[0]
    ambiguous = _is_ambiguous(best_matches)

    suggestions = [
        _catalogue_entry_to_suggestion(catalogue[name], score)
        for name, score, _ in best_matches[:max_suggestions]
        if name in catalogue
    ]

    if best_score < review_threshold:
        return {
            **base_response,
            'confidence': round(float(best_score), 2),
            'match_type': 'unresolved',
            'needs_review': True,
            'suggestions': suggestions,
        }

    best_entry = catalogue[best_name]
    auto_accept = best_score >= accept_threshold and not ambiguous

    return {
        **base_response,
        'canonical_inci': best_entry.get('canonical_inci'),
        'normalised_name': best_name,
        'confidence': round(float(best_score), 2),
        'match_type': 'fuzzy' if best_variant_label == 'normalised' else f'fuzzy:{best_variant_label}',
        'needs_review': not auto_accept,
        'ambiguous': ambiguous,
        'suggestions': suggestions,
    }


def resolve_ingredients(
    raw_ingredients: Iterable[str],
    catalogue: dict[str, dict[str, Any]],
    *,
    include_context: bool = False,
) -> list[dict[str, Any]]:
    """Resuelve una lista de ingredientes ya separada."""
    resolved = []
    for raw in raw_ingredients:
        item = resolve_ingredient(raw, catalogue)
        if include_context and item.get('canonical_inci'):
            item['context'] = lookup_ingredient(item['canonical_inci'], catalogue)
        resolved.append(item)
    return resolved


def lookup_ingredient(
    canonical_inci: str,
    catalogue: dict[str, dict[str, Any]],
    *,
    max_cosing_records: int = 5,
    max_regulatory_records: int = 5,
    max_regulatory_text_chars: int = 900,
) -> dict[str, Any] | None:
    """
    Recupera contexto compacto para un ingrediente ya resuelto.

    No devuelve necesariamente todos los registros completos, para evitar meter a la IA
    un contexto enorme. El catálogo completo sigue estando disponible en local.
    """
    norm = normalise_text(canonical_inci)
    entry = catalogue.get(norm)
    if not entry:
        return None

    cosing_records = entry.get('cosing_records', [])[:max_cosing_records]
    regulatory_records = []

    for record in entry.get('regulatory_records', [])[:max_regulatory_records]:
        metadata = record.get('metadata') or {}
        text = record.get('text') or ''
        if len(text) > max_regulatory_text_chars:
            text = text[:max_regulatory_text_chars].rstrip() + '...'

        regulatory_records.append({
            'id': record.get('id'),
            'annex': record.get('annex') or metadata.get('annex_number'),
            'regulation_class': metadata.get('regulation_class'),
            'regulation_class_es': metadata.get('regulation_class_es'),
            'has_use_conditions': metadata.get('has_use_conditions'),
            'has_warnings': metadata.get('has_warnings'),
            'has_concentration_limits': metadata.get('has_concentration_limits'),
            'requires_label_warning': metadata.get('requires_label_warning'),
            'max_concentration_ready': metadata.get('max_concentration_ready'),
            'warnings_text': metadata.get('warnings_text'),
            'use_conditions': metadata.get('use_conditions'),
            'text': text,
        })

    return {
        'canonical_inci': entry.get('canonical_inci'),
        'normalised_name': entry.get('normalised_name'),
        'in_glossary': bool(entry.get('in_glossary')),
        'has_cosing': bool(entry.get('has_cosing')),
        'has_regulatory': bool(entry.get('has_regulatory')),
        'functions': entry.get('functions', []),
        'annexes': entry.get('annexes', []),
        'cas_numbers': entry.get('cas_numbers', []),
        'ec_numbers': entry.get('ec_numbers', []),
        'classifications': entry.get('classifications', []),
        'cosing_records': cosing_records,
        'regulatory_records': regulatory_records,
    }


def resolve_ocr_text(
    ocr_text: str,
    catalogue: dict[str, dict[str, Any]],
    *,
    include_context: bool = False,
) -> dict[str, Any]:
    """Pipeline completo: texto OCR -> ingredientes separados -> ingredientes resueltos."""
    parsed = split_ingredients(ocr_text)
    resolved = resolve_ingredients(parsed, catalogue, include_context=include_context)

    return {
        'parsed_ingredients': parsed,
        'resolved_ingredients': resolved,
        'total_parsed': len(parsed),
        'total_resolved': sum(1 for item in resolved if item.get('canonical_inci')),
        'total_needs_review': sum(1 for item in resolved if item.get('needs_review')),
    }


def _demo_text() -> str:
    return (
        'Ingredients: Aqua/Water/Eau, Giycerin, Niacinamlde, '
        '1,2-Hexanediol, SODlUM HYALURONATE, T0COPHEROL, Parfum'
    )


def main() -> None:
    parser = argparse.ArgumentParser(description='Prueba rápida del motor de ingredientes.')
    parser.add_argument('--catalogue', default=str(CATALOGUE_PATH), help='Ruta a ingredient_catalogue.json')
    parser.add_argument('--text', default=_demo_text(), help='Texto OCR o lista de ingredientes a resolver')
    parser.add_argument('--with-context', action='store_true', help='Incluye contexto compacto de CosIng/regulatory')
    args = parser.parse_args()

    print('Cargando catálogo...')
    catalogue = load_catalogue(args.catalogue)
    result = resolve_ocr_text(args.text, catalogue, include_context=args.with_context)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
