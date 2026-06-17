import pandas as pd
import unicodedata
import re

# Cargar el archivo Excel original
archivo_entrada = 'C:/Users/Pepe/Desktop/codigos TFG/formar BDs/Annex3.xlsx'
df = pd.read_excel(archivo_entrada, header=None)  # Cargar sin ninguna fila como encabezado

# Eliminar las primeras 7 filas (0–7)
df = df.drop(index=range(8))

# Asignar los nuevos nombres de columna (RAG-friendly)
nombres_columnas = [
    'reference_number',               # Reference Number
    'chemical_name_inn',              # Chemical name / INN
    'inci',
    'cas_number',                     # CAS Number
    'ec_number',                      # EC Number
    'product_type_body_parts',
    'max_concentration_ready',
    'other_info',
    'warnings_text',
    'regulation',                     # Regulation
    'other_directives_regulations',   # Other Directives/Regulations
    'sccs_opinions',                  # SCCS opinions
    'chemical_iupac_name',            # Chemical/IUPAC Name
    'identified_substances',          # Identified INGREDIENTS or substances e.g.
    'cmr',                            # CMR
    'update_date'                     # Update date
]

df.columns = nombres_columnas

# Añadir columna regulation_class
#-----------------------------------------------------------------------------------------------------
# parser = argparse.ArgumentParser()
# parser.add_argument("--tipo", required=True, help="anexo3, anexo5 o anexo6")
# parser.add_argument("--file", required=True, help="Ruta al fichero XLSX")
# args = parser.parse_args()

# if args.tipo == "anexo3":
#     regulation_class_value = "REGULATED"
# elif args.tipo == "anexo5":
#     regulation_class_value = "AUTHORIZED_PRESERVATIVE"
# elif args.tipo == "anexo6":
#     regulation_class_value = "AUTHORIZED_UV_FILTER"
# else:
#     raise ValueError(f"Tipo de anexo no reconocido: {args.tipo}")
#-------------------------------------------------------------------------------------------------------
df['regulation_class'] = 'REGULATED'  ##DISTINCION ENTRE DISTINTOS ANEXOS
df['substances_indexed'] = None
df['regulatory_conditions_indexed'] = None

# Eliminar columnas que no quieres mantener (usando ya los nombres nuevos)
df = df.drop(
    columns=[
        'reference_number',
        'regulation',
        'other_directives_regulations',
        'chemical_iupac_name',
        'update_date'
    ],
    errors='ignore'
)

# --- Normalización de valores nulos ---

# 1) Convertir cadenas vacías "" en valores nulos (para todas las columnas)
df = df.replace('', pd.NA)

# 2) En ec_number, el valor "-" realmente significa "sin dato" -> también lo convertimos a nulo
if 'ec_number' in df.columns:
    df['ec_number'] = df['ec_number'].replace('-', pd.NA)

# 3) En cas_number, el "-" también significa "sin dato" (si quieres tratarlo igual)
if 'cas_number' in df.columns:
    df['cas_number'] = df['cas_number'].replace('-', pd.NA)

def strip_everywhere(value):
    # Si es lista, limpiamos cada elemento
    if isinstance(value, list):
        cleaned = [str(v).strip() for v in value]
        # quitamos los elementos vacíos por si acaso
        cleaned = [v for v in cleaned if v != ""]
        return cleaned or pd.NA

    # Si es string suelto
    if isinstance(value, str):
        v = value.strip()
        return v if v != "" else pd.NA

    # El resto (NaN, números, etc.) se queda igual
    return value

# Aplicar a todo el DataFrame (después de hacer las listas y las mayúsculas)
df = df.applymap(strip_everywhere)

# =========================================================
# BLOQUE substances_indexed
# =========================================================

CAS_VALUE_PATTERN = re.compile(r'(?<!\d)(\d{2,7}-\d{2}-\d)(?!\d)')
EC_VALUE_PATTERN = re.compile(r'(?<!\d)(\d{3}-\d{3}-\d)(?!\d)')

NUMERIC_REF_PATTERN = re.compile(r'\[\s*(\d+)\s*\]|\(\s*(\d+)\s*\)')
ANY_REF_PATTERN = re.compile(r'\[\s*(\d+)\s*\]|\(\s*([A-Za-z0-9]+)\s*\)')

ROMAN_TOKENS = {'i', 'ii', 'iii', 'iv', 'v', 'vi', 'vii', 'viii', 'ix', 'x'}
STEREO_TOKENS = {'E', 'Z', 'R', 'S'}


def normalize_indexed_text(text):
    if pd.isna(text):
        return None

    text = str(text)
    text = text.replace('\xa0', ' ')
    text = text.replace('\u00ad', '')
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def is_alpha_token(token):
    token = token.lower()
    return bool(re.fullmatch(r'[a-z]', token)) and token not in ROMAN_TOKENS


def is_roman_token(token):
    return token.lower() in ROMAN_TOKENS


def append_unique(mapping, ref, value):
    if value is None:
        return

    if ref not in mapping:
        mapping[ref] = []

    if isinstance(value, list):
        for v in value:
            if v is not None and v not in mapping[ref]:
                mapping[ref].append(v)
    else:
        if value not in mapping[ref]:
            mapping[ref].append(value)


def collapse_single_or_list(values):
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return values


TRASH_EXACT = {
    'and', 'or', '&', 'to', 'for', 'of', 'the',
    'and/or', 'or/and'
}


def clean_edges(text):
    text = re.sub(r'^[\s,;:/\-\.]+', '', text)
    text = re.sub(r'[\s,;:/\-\.]+$', '', text)
    return text.strip()


def is_trash_segment(text):
    if not text:
        return True

    low = text.lower().strip()

    if low in TRASH_EXACT:
        return True

    # Solo símbolos o conectores
    if re.fullmatch(r'[\W_&/,\.;:\-]+', text):
        return True

    return False


def clean_text_segment(segment):
    if segment is None:
        return None

    text = normalize_indexed_text(segment)
    if not text:
        return None

    text = clean_edges(text)

    # conectores sueltos al principio
    text = re.sub(
        r'^(?:and|or|to|for|of|the|and/or)\b\s*',
        '',
        text,
        flags=re.IGNORECASE
    )

    # conectores sueltos al final
    text = re.sub(
        r'\s*\b(?:and|or|to|for|of|the|and/or)\b$',
        '',
        text,
        flags=re.IGNORECASE
    )

    text = clean_edges(text)

    if is_trash_segment(text):
        return None

    return text or None


def clean_chemical_name_segment(segment):
    text = clean_text_segment(segment)
    if not text:
        return None

    # caso típico de ruido en mezclas
    text = re.sub(
        r'\s+\bin dispersing agent\b.*$',
        '',
        text,
        flags=re.IGNORECASE
    )

    # si el segmento entero es solo contexto, se descarta
    if re.match(r'^(?:in|with|for)\b', text, flags=re.IGNORECASE):
        return None

    text = clean_edges(text)

    if is_trash_segment(text):
        return None

    return text or None

def is_valid_cas(text):
    return bool(re.fullmatch(r'\d{2,7}-\d{2}-\d', str(text).strip()))


def is_valid_ec(text):
    return bool(re.fullmatch(r'\d{3}-\d{3}-\d', str(text).strip()))


def normalize_code_text(text):
    if text is None:
        return ''

    text = normalize_indexed_text(text)
    if not text:
        return ''

    # Quitar refs estructurales dentro de CAS/EC: [1], (1), etc.
    text = re.sub(r'\[\s*\d+\s*\]|\(\s*\d+\s*\)', '', text)

    # Reparar espacios rotos dentro de códigos reales: 232-458- 4 -> 232-458-4
    text = re.sub(r'(?<=\d)\s*-\s*(?=\d)', '-', text)

    # Compactar espacios
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def split_codes_smart(line, validator):
    tokens = line.split()

    if not tokens:
        return []

    parts = []
    current = tokens[0]

    for token in tokens[1:]:
        merged = current + token

        # Dos códigos válidos separados por espacio -> split real
        if validator(current) and validator(token):
            parts.append(current)
            current = token

        # El espacio había roto un código -> unir
        elif validator(merged):
            current = merged

        # current ya era válido pero token no
        elif validator(current):
            parts.append(current)
            current = token

        # token ya era válido pero current no
        elif validator(token):
            parts.append(current)
            current = token

        # Ninguno encaja -> conservar provisionalmente
        else:
            current = current + ' ' + token

    parts.append(current)
    return parts


def split_codes_to_list(value, code_type):
    if pd.isna(value):
        return value

    text = normalize_code_text(value)
    if not text:
        return pd.NA

    # Separadores claros de multivalor:
    # / ; ,  y también " - " o " -- " cuando NO forman parte del código
    for sep in ['/', ';', ',']:
        text = text.replace(sep, '\n')

    text = re.sub(r'\s+-{1,2}\s+', '\n', text)

    validator = is_valid_cas if code_type == 'cas' else is_valid_ec
    pattern = CAS_VALUE_PATTERN if code_type == 'cas' else EC_VALUE_PATTERN

    parts = []

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue

        # Reintento de reparación por si quedaban espacios internos
        line = re.sub(r'(?<=\d)\s*-\s*(?=\d)', '-', line)

        parts.extend(split_codes_smart(line, validator))

    cleaned = []
    seen = set()

    for part in parts:
        part = re.sub(r'(?<=\d)\s*-\s*(?=\d)', '-', str(part).strip())

        # Basura tipo "-", "--", "- -- -"
        if not part or re.fullmatch(r'[-\s]+', part):
            continue

        candidates = [part] if validator(part) else pattern.findall(part)

        for code in candidates:
            code = str(code).strip()
            if validator(code) and code not in seen:
                cleaned.append(code)
                seen.add(code)

    if not cleaned:
        return pd.NA

    return cleaned

def extract_codes_from_segment(segment, code_type):
    if segment is None:
        return None

    cleaned = split_codes_to_list(segment, code_type)

    if isinstance(cleaned, list):
        if len(cleaned) == 1:
            return cleaned[0]
        return cleaned

    if pd.isna(cleaned):
        return None

    return cleaned

def only_separators(segment):
    if segment is None:
        return True

    text = normalize_indexed_text(segment) or ''
    text = re.sub(r'[\[\]\(\)0-9]', '', text)
    text = text.strip()

    if not text:
        return True

    return bool(re.fullmatch(r'[/;,\-–—:&\s\.]*', text))


def has_meaningful_text(segment):
    if segment is None:
        return False

    text = normalize_indexed_text(segment) or ''
    text = re.sub(r'[\s,;:/\-.()%]+', '', text)

    return bool(text)


def is_legal_ref_context(text, start_pos):
    window = text[max(0, start_pos - 40):start_pos]
    window = normalize_indexed_text(window) or ''
    window = window.lower()

    return bool(re.search(r'(article|art\.)\s*\d+\s*$|point\s*$|paragraph\s*$|para\.\s*$', window))


def should_ignore_generic_ref(text, match, field_name):
    # refs jurídicas tipo Article 19(1), point (g)
    if is_legal_ref_context(text, match.start()):
        return True

    # estereoquímica en nombres químicos: (E), (Z), (R), (S)
    raw_token = match.group(2)
    if field_name == 'chemical_name_inn' and raw_token in STEREO_TOKENS:
        return True

    return False


def next_non_ignored_token(text, matches, start_idx, field_name):
    for j in range(start_idx, len(matches)):
        m = matches[j]

        # [1]
        if m.group(1):
            if not is_legal_ref_context(text, m.start()):
                return str(m.group(1)).lower()
            continue

        # (algo)
        if should_ignore_generic_ref(text, m, field_name):
            continue

        token = (m.group(2) or '').strip().lower()
        if token:
            return token

    return None


def parse_numeric_before_map(text, extractor, field_name):
    """
    Caso tipo:
    'Substance A [1]; Substance B [2]'
    '123-45-6 [1] / 789-10-1 [2]'
    """
    text = normalize_indexed_text(text)
    if not text:
        return {}

    matches = [
        m for m in NUMERIC_REF_PATTERN.finditer(text)
        if not is_legal_ref_context(text, m.start())
    ]

    if len(matches) < 2:
        return {}

    result = {}
    prev_end = 0
    last_value = None

    for match in matches:
        ref = str(match.group(1) or match.group(2))
        segment = text[prev_end:match.start()]
        cleaned = extractor(segment)

        # Caso tipo: "221-470-5 [2] [3]"
        if cleaned is None and last_value is not None and only_separators(segment):
            cleaned = last_value

        if cleaned is not None:
            append_unique(result, ref, cleaned)
            last_value = cleaned

        prev_end = match.end()

    return {ref: collapse_single_or_list(values) for ref, values in result.items()}


def extract_after_refs(text, field_name):
    """
    Convierte refs en secuencia con soporte para:
    (1), (2)
    (a), (b)
    (a) + (i) -> a.i
    pero ignorando refs jurídicas y paréntesis químicos falsos.
    """
    text = normalize_indexed_text(text)
    if not text:
        return []

    matches = list(ANY_REF_PATTERN.finditer(text))
    refs = []

    current_alpha = None
    current_alpha_end = None

    for idx, match in enumerate(matches):
        # Caso [1]
        if match.group(1):
            if is_legal_ref_context(text, match.start()):
                continue

            ref = str(match.group(1))
            refs.append((match.start(), match.end(), ref))
            continue

        # Caso (algo)
        if should_ignore_generic_ref(text, match, field_name):
            continue

        raw_token = (match.group(2) or '').strip()
        token = raw_token.lower()

        if token.isdigit():
            ref = token

        elif is_alpha_token(token):
            current_alpha = token
            current_alpha_end = match.end()
            ref = token

        elif is_roman_token(token):
            # Resolver la ambigüedad de (i):
            # - si viene tras (a) sin texto entre medias => a.i
            # - si viene como secuencia alfabética real ... (h) texto (i) texto (j) ...
            #   entonces debe quedarse como i
            if token == 'i':
                parent_has_own_text = (
                    current_alpha is not None
                    and current_alpha_end is not None
                    and has_meaningful_text(text[current_alpha_end:match.start()])
                )

                next_token = next_non_ignored_token(text, matches, idx + 1, field_name)
                looks_like_alpha_sequence = next_token is not None and re.fullmatch(r'[j-z]', next_token)

                if current_alpha is None or parent_has_own_text or looks_like_alpha_sequence:
                    current_alpha = 'i'
                    current_alpha_end = match.end()
                    ref = 'i'
                else:
                    ref = f"{current_alpha}.i"
            else:
                ref = f"{current_alpha}.{token}" if current_alpha else token

        else:
            continue

        refs.append((match.start(), match.end(), ref))

    return refs


def parse_after_map(text, extractor, field_name):
    """
    Caso tipo:
    '(a) Hair products (b) Nail products'
    '(a) (i) 8% (ii) 10% (b) 5%'
    '(1) Name A (2) Name B'
    """
    text = normalize_indexed_text(text)
    if not text:
        return {}

    refs = extract_after_refs(text, field_name)
    if len(refs) < 2:
        return {}

    result = {}

    for i, (_, end, ref) in enumerate(refs):
        next_start = refs[i + 1][0] if i + 1 < len(refs) else len(text)
        segment = text[end:next_start]
        cleaned = extractor(segment)

        if cleaned is not None:
            append_unique(result, ref, cleaned)

    return {ref: collapse_single_or_list(values) for ref, values in result.items()}


def choose_best_map(*maps):
    maps = [m for m in maps if m]
    if not maps:
        return {}

    def score(mapping):
        total_len = 0
        for v in mapping.values():
            if isinstance(v, list):
                total_len += sum(len(str(x)) for x in v)
            else:
                total_len += len(str(v))
        return (len(mapping), total_len)

    return max(maps, key=score)

def extract_field_map(value, field_name):
    if pd.isna(value):
        return {}

    if field_name == 'chemical_name_inn':
        return choose_best_map(
            parse_numeric_before_map(value, clean_chemical_name_segment, field_name),
            parse_after_map(value, clean_chemical_name_segment, field_name)
        )

    if field_name == 'cas_number':
        return choose_best_map(
            parse_numeric_before_map(value, lambda seg: extract_codes_from_segment(seg, 'cas'), field_name),
            parse_after_map(value, lambda seg: extract_codes_from_segment(seg, 'cas'), field_name)
        )

    if field_name == 'ec_number':
        return choose_best_map(
            parse_numeric_before_map(value, lambda seg: extract_codes_from_segment(seg, 'ec'), field_name),
            parse_after_map(value, lambda seg: extract_codes_from_segment(seg, 'ec'), field_name)
        )

    if field_name in ['product_type_body_parts', 'max_concentration_ready', 'other_info', 'warnings_text']:
        return parse_after_map(value, clean_text_segment, field_name)

    return {}

def expand_parent_values(mapping, refs):
    """
    Si existe 'a' y luego hay 'a.i' / 'a.ii', heredamos el valor padre
    cuando el hijo no tenga valor propio en ese campo.
    """
    if not mapping:
        return {}

    result = dict(mapping)

    for ref in refs:
        if '.' in str(ref) and ref not in result:
            parent = str(ref).split('.', 1)[0]
            if parent in result:
                result[ref] = result[parent]

    return result

ALPHA_ORDER = {chr(ord('a') + i): i + 1 for i in range(26)}
ROMAN_ORDER = {
    'i': 1, 'ii': 2, 'iii': 3, 'iv': 4, 'v': 5,
    'vi': 6, 'vii': 7, 'viii': 8, 'ix': 9, 'x': 10
}


def get_clear_numeric_refs(refs):
    nums = sorted({int(r) for r in refs if str(r).isdigit()})

    valid = []
    expected = 1

    for n in nums:
        if n == expected:
            valid.append(str(n))
            expected += 1
        elif n > expected:
            break

    return set(valid) if len(valid) >= 2 else set()


def get_clear_alpha_refs(refs):
    letters = sorted(
        {str(r).lower() for r in refs if re.fullmatch(r'[a-z]', str(r).lower())},
        key=lambda x: ALPHA_ORDER[x]
    )

    valid = []
    expected = 1

    for letter in letters:
        idx = ALPHA_ORDER[letter]

        if idx == expected:
            valid.append(letter)
            expected += 1
        elif idx > expected:
            break

    return set(valid) if len(valid) >= 2 else set()


def get_clear_roman_refs(refs, valid_alpha_refs):
    roman_children = {}

    for ref in refs:
        ref = str(ref).lower()

        if '.' not in ref:
            continue

        parent, child = ref.split('.', 1)

        if parent not in valid_alpha_refs:
            continue

        if child not in ROMAN_ORDER:
            continue

        roman_children.setdefault(parent, set()).add(child)

    valid = set()

    for parent, children in roman_children.items():
        ordered = sorted(children, key=lambda x: ROMAN_ORDER[x])

        seq = []
        expected = 1

        for child in ordered:
            idx = ROMAN_ORDER[child]

            if idx == expected:
                seq.append(child)
                expected += 1
            elif idx > expected:
                break

        if len(seq) >= 2:
            for child in seq:
                valid.add(f'{parent}.{child}')

    return valid


def get_clear_refs(refs):
    refs = {str(r).lower() for r in refs}

    valid_numeric = get_clear_numeric_refs(refs)
    valid_alpha = get_clear_alpha_refs(refs)
    valid_roman = get_clear_roman_refs(refs, valid_alpha)

    return valid_numeric | valid_alpha | valid_roman

def classify_substances_indexed_row(row):
    fields = ['chemical_name_inn', 'cas_number', 'ec_number']
    refs = set()

    for field in fields:
        field_map = extract_field_map(row.get(field), field)
        refs.update(field_map.keys())

    clear_refs = get_clear_refs(refs)
    return len(clear_refs) >= 2


def classify_regulatory_conditions_indexed_row(row):
    fields = [
        'product_type_body_parts',
        'max_concentration_ready',
        'other_info',
        'warnings_text'
    ]
    refs = set()

    for field in fields:
        field_map = extract_field_map(row.get(field), field)
        refs.update(field_map.keys())

    clear_refs = get_clear_refs(refs)
    return len(clear_refs) >= 2


def sort_ref_key(ref):
    ref = str(ref)

    if ref.isdigit():
        return (0, int(ref), 0)

    if '.' in ref:
        left, right = ref.split('.', 1)
        roman_order = {
            'i': 1, 'ii': 2, 'iii': 3, 'iv': 4, 'v': 5,
            'vi': 6, 'vii': 7, 'viii': 8, 'ix': 9, 'x': 10
        }
        return (1, left, roman_order.get(right.lower(), 999))

    return (1, ref, 0)


def build_substances_indexed(row):
    if not classify_substances_indexed_row(row):
        return None

    chemical_map = extract_field_map(row.get('chemical_name_inn'), 'chemical_name_inn')
    cas_map = extract_field_map(row.get('cas_number'), 'cas_number')
    ec_map = extract_field_map(row.get('ec_number'), 'ec_number')

    all_refs = (
        set(chemical_map.keys()) |
        set(cas_map.keys()) |
        set(ec_map.keys())
    )

    refs = sorted(get_clear_refs(all_refs), key=sort_ref_key)

    if len(refs) < 2:
        return None

    substances = []

    for ref in refs:
        item = {
            'ref': str(ref),
            'chemical_name_inn': chemical_map.get(ref),
            'cas_number': cas_map.get(ref),
            'ec_number': ec_map.get(ref)
        }

        if any(
            item[k] is not None
            for k in ['chemical_name_inn', 'cas_number', 'ec_number']
        ):
            substances.append(item)

    return substances if substances else None


def build_regulatory_conditions_indexed(row):
    if not classify_regulatory_conditions_indexed_row(row):
        return None

    product_map = extract_field_map(row.get('product_type_body_parts'), 'product_type_body_parts')
    max_map = extract_field_map(row.get('max_concentration_ready'), 'max_concentration_ready')
    other_map = extract_field_map(row.get('other_info'), 'other_info')
    warnings_map = extract_field_map(row.get('warnings_text'), 'warnings_text')

    all_refs = (
        set(product_map.keys()) |
        set(max_map.keys()) |
        set(other_map.keys()) |
        set(warnings_map.keys())
    )

    refs = sorted(get_clear_refs(all_refs), key=sort_ref_key)

    if len(refs) < 2:
        return None

    product_map = expand_parent_values(product_map, refs)
    max_map = expand_parent_values(max_map, refs)
    other_map = expand_parent_values(other_map, refs)
    warnings_map = expand_parent_values(warnings_map, refs)

    conditions = []

    for ref in refs:
        item = {
            'ref': str(ref),
            'product_type_body_parts': product_map.get(ref),
            'max_concentration_ready': max_map.get(ref),
            'other_info': other_map.get(ref),
            'warnings_text': warnings_map.get(ref)
        }

        if any(
            item[k] is not None
            for k in [
                'product_type_body_parts',
                'max_concentration_ready',
                'other_info',
                'warnings_text'
            ]
        ):
            conditions.append(item)

    return conditions if conditions else None

# --- Función para columnas tipo texto (separadas por saltos de línea) ---
def split_newlines_to_list(value):
    if pd.isna(value):
        return value
    
    text = str(value)
    parts = [p.strip() for p in text.splitlines()]
    parts = [p for p in parts if p]

    if not parts:
        return pd.NA
    
    return parts  # siempre lista

# Detectar filas con sustancias indexadas
substances_indexed_mask = df.apply(classify_substances_indexed_row, axis=1)

# Detectar filas con condiciones/regulaciones indexadas
regulatory_conditions_indexed_mask = df.apply(classify_regulatory_conditions_indexed_row, axis=1)

# Construir substances_indexed manteniendo el top-level intacto
df.loc[substances_indexed_mask, 'substances_indexed'] = df.loc[substances_indexed_mask].apply(
    build_substances_indexed,
    axis=1
)

# Construir regulatory_conditions_indexed
df.loc[regulatory_conditions_indexed_mask, 'regulatory_conditions_indexed'] = df.loc[regulatory_conditions_indexed_mask].apply(
    build_regulatory_conditions_indexed,
    axis=1
)

# Para CAS/EC top-level solo dejamos crudo cuando sí hay sustancias indexadas
simple_mask = ~substances_indexed_mask

# 1) identified_substances -> lista (ya lo tenías)
if 'identified_substances' in df.columns:
    df['identified_substances'] = df['identified_substances'].apply(split_newlines_to_list)

# 2) cmr -> lista de motivos (puede venir con "\n")
if 'cmr' in df.columns:
    df['cmr'] = df['cmr'].apply(split_newlines_to_list)

# 3) cas_number -> lista (por si hay "132-60-5 / 5949-18-8", etc.)
if 'cas_number' in df.columns:
    df.loc[simple_mask, 'cas_number'] = df.loc[simple_mask, 'cas_number'].apply(
        lambda x: split_codes_to_list(x, 'cas')
    )

# 4) ec_number -> lista (por si hay "205-067-1 / 227-710-5", etc.)
if 'ec_number' in df.columns:
    df.loc[simple_mask, 'ec_number'] = df.loc[simple_mask, 'ec_number'].apply(
        lambda x: split_codes_to_list(x, 'ec')
    )

# product_type_body_parts, max_concentration_ready, other_info -> listas
for col in ['product_type_body_parts', 'max_concentration_ready', 'other_info']:
    if col in df.columns:
        df[col] = df[col].apply(split_newlines_to_list)

def to_upper_list(value):
    # Si es lista, ponemos todo en mayúsculas y strip
    if isinstance(value, list):
        return [str(v).strip().upper() for v in value]
    # Si es string suelto (por si acaso), también lo pasamos a mayúsculas
    if isinstance(value, str):
        return value.strip().upper()
    # Si es pd.NA / None / lo que sea raro, lo devolvemos tal cual
    return value

# INCI (string o null)
if 'inci' in df.columns:
    df['inci'] = df['inci'].apply(
        lambda x: x.strip().upper() if isinstance(x, str) else x
    )

# identified_substances (lista o null)
if 'identified_substances' in df.columns:
    df['identified_substances'] = df['identified_substances'].apply(to_upper_list)

# cmr (lista o null)
if 'cmr' in df.columns:
    df['cmr'] = df['cmr'].apply(to_upper_list)

def normalize_multiline_text(value):
    if pd.isna(value):
        return value
    text = str(value)
    parts = [p.strip() for p in text.splitlines() if p.strip()]
    if not parts:
        return pd.NA
    
    # Propuesta: El punto ayuda al modelo de embedding a separar conceptos semánticos
    return ". ".join(parts).replace("..", ".")

for col in ['warnings_text', 'sccs_opinions']:
    if col in df.columns:
        df[col] = df[col].apply(normalize_multiline_text)


# --- Normalización fuerte de Unicode y comillas/guiones raros ---

QUOTE_HYPHEN_MAP = {
    # Comillas simples “raras” y similares
    "\u2018": "'",  # ‘
    "\u2019": "'",  # ’
    "\u201A": "'",  # ‚
    "\u201B": "'",  # ‛
    "\u2032": "'",  # ′ (prime)

    # Comillas dobles “inteligentes”
    "\u201C": '"',  # “
    "\u201D": '"',  # ”
    "\u201E": '"',  # „
    "\u201F": '"',  # ‟

    # Guiones raros
    "\u2010": "-",  # hyphen
    "\u2011": "-",  # non-breaking hyphen
    "\u2012": "-",  # figure dash
    "\u2013": "-",  # en dash
    "\u2014": "-",  # em dash
    "\u2015": "-",  # horizontal bar

    # Soft hyphen (lo quitamos)
    "\u00AD": "",   # soft hyphen, invisible
}

ZERO_WIDTH_CHARS = [
    "\u200B",  # zero width space
    "\u200C",  # zero width non-joiner
    "\u200D",  # zero width joiner
    "\uFEFF",  # zero width no-break space (BOM)
]

def _normalize_text(s: str) -> str:
    # 1) Normalización Unicode fuerte
    s = unicodedata.normalize("NFKC", s)

    # 2) Sustituir espacio no quebrable por espacio normal
    s = s.replace("\u00A0", " ")

    # 3) Quitar caracteres de ancho cero
    for ch in ZERO_WIDTH_CHARS:
        s = s.replace(ch, "")

    # 4) Normalizar comillas y guiones raros
    for bad, good in QUOTE_HYPHEN_MAP.items():
        s = s.replace(bad, good)

    # 5) Colapsar espacios múltiples
    s = re.sub(r"\s+", " ", s)

    return s.strip()


def normalize_unicode_value(value):
    """Normaliza strings en profundidad (también dentro de listas)."""
    if isinstance(value, list):
        return [normalize_unicode_value(v) for v in value]
    if isinstance(value, str):
        return _normalize_text(value)
    return value


# Aplicar a TODO el DataFrame al final del pipeline
df = df.applymap(normalize_unicode_value)



# 🔹 Guardar el archivo modificado en formato JSONL
archivo_salida = 'C:/Users/Pepe/Desktop/codigos TFG/formar BDs/Annex3_limpioNUEVO.jsonl'

# orient='records'  -> una fila = un objeto JSON
# lines=True        -> una línea por objeto = JSONL
# force_ascii=False -> mantiene tildes y caracteres raros en UTF-8
json_str = df.to_json(orient='records', lines=True, force_ascii=False)

with open(archivo_salida, 'w', encoding='utf-8') as f:
    f.write(json_str.replace(r'\/', '/'))

print(f"Archivo RAG-friendly guardado en: {archivo_salida}")