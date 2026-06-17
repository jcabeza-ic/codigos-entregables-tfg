import pandas as pd
import re
import json
import math

# Cargar el archivo Excel original
archivo_entrada = 'C:/Users/Pepe/Desktop/codigos TFG/formar BDs/Annex2.xlsx'
df = pd.read_excel(archivo_entrada, header=None)  # Cargar sin ninguna fila como encabezado

# Eliminar las primeras 7 filas (0–7)
df = df.drop(index=range(8))

# Asignar los nuevos nombres de columna (RAG-friendly)
nombres_columnas = [
    'reference_number',               # Reference Number
    'chemical_name_inn',              # Chemical name / INN
    'cas_number',                     # CAS Number
    'ec_number',                      # EC Number
    'regulation',                     # Regulation
    'other_directives_regulations',   # Other Directives/Regulations
    'sccs_opinions',                  # SCCS opinions
    'chemical_iupac_name',            # Chemical/IUPAC Name
    'identified_substances',          # Identified INGREDIENTS or substances e.g.
    'cmr',                            # CMR
    'update_date'                     # Update date
]

df.columns = nombres_columnas

# Agregar columnas vacías en posiciones específicas (también con nombres RAG-friendly)
df.insert(2, 'inci', '')
df.insert(5, 'product_type_body_parts', '')
df.insert(6, 'max_concentration_ready', '')
df.insert(7, 'other_info', '')
df.insert(8, 'warnings_text', '')

# Añadir columna regulation_class
df['regulation_class'] = 'PROHIBITED'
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
    df['ec_number'] = df['ec_number'].replace(['-', '--'], pd.NA)

# 3) En cas_number, el "-" también significa "sin dato" (si quieres tratarlo igual)
if 'cas_number' in df.columns:
    df['cas_number'] = df['cas_number'].replace(['-', '--'], pd.NA)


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

STRUCTURAL_REF_PATTERN = re.compile(r'\[(\d+)\](?=\s|$|[\/;,])')
EXPLICIT_NULL = '__EXPLICIT_NULL__'

def extract_structural_refs(text):
    if pd.isna(text):
        return []

    text = str(text)
    refs = STRUCTURAL_REF_PATTERN.findall(text)

    return sorted(set(int(r) for r in refs))


def classify_indexed_row(row):
    chem_refs = set(extract_structural_refs(row.get('chemical_name_inn')))
    cas_refs = set(extract_structural_refs(row.get('cas_number')))
    ec_refs = set(extract_structural_refs(row.get('ec_number')))

    # Caso 1: claramente indexada con chemical_name_inn + al menos una columna de códigos
    if len(chem_refs) >= 2 and (len(cas_refs) >= 2 or len(ec_refs) >= 2):
        if chem_refs == cas_refs or chem_refs == ec_refs or chem_refs == (cas_refs & ec_refs):
            return True

    # Caso 2: indexada en CAS y EC aunque chemical_name_inn sea más general
    if len(cas_refs) >= 2 and cas_refs == ec_refs:
        return True

    return False

def is_valid_cas(text):
    return bool(re.fullmatch(r'\d{2,7}-\d{2}-\d', text))

def is_valid_ec(text):
    return bool(re.fullmatch(r'\d{3}-\d{3}-\d', text))

def split_codes_smart(line, validator):
    tokens = line.split()

    if not tokens:
        return []

    parts = []
    current = tokens[0]

    for token in tokens[1:]:
        merged = current + token

        # Caso 1: son dos códigos válidos separados por espacio -> split real
        if validator(current) and validator(token):
            parts.append(current)
            current = token

        # Caso 2: el espacio estaba rompiendo un código -> unir
        elif validator(merged):
            current = merged

        # Caso 3: current ya era válido pero token no
        elif validator(current):
            parts.append(current)
            current = token

        # Caso 4: token ya era válido pero current no
        elif validator(token):
            parts.append(current)
            current = token

        # Caso 5: ninguno encaja -> conservar de forma conservadora
        else:
            current = current + ' ' + token

    parts.append(current)
    return parts

# --- Función para códigos tipo CAS / EC con varios valores ---
def split_codes_to_list(value, code_type):
    if pd.isna(value):
        return value
    
    text = str(value).strip()

    # 1) Eliminar referencias tipo [1], [2], ..., [10]
    text = re.sub(r'\[\d+\]', '', text)

    # 2) Normalizar separadores típicos de multi-valor: "/", ";" y ","
    for sep in ['/', ';', ',']:
        text = text.replace(sep, '\n')

    # 3) Elegir validador según columna
    validator = is_valid_cas if code_type == 'cas' else is_valid_ec

    # 4) Resolver espacios de forma inteligente
    parts = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts.extend(split_codes_smart(line, validator))

    # 5) Limpiar vacíos y elementos formados solo por guiones y/o espacios
    parts = [p.strip() for p in parts]
    parts = [p for p in parts if p and not re.fullmatch(r'[-\s]+', p)]

    if not parts:
        return pd.NA
    
    return parts

def normalize_indexed_text(text):
    if pd.isna(text):
        return None

    text = str(text)
    text = text.replace('\xa0', ' ')   # non-breaking space
    text = text.replace('\u00ad', '')  # soft hyphen
    return text


def append_unique(mapping, ref, value):
    if value is None:
        return

    if ref not in mapping:
        mapping[ref] = []

    if isinstance(value, list):
        for v in value:
            if v not in mapping[ref]:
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


def clean_indexed_name_segment(segment):
    if segment is None:
        return None

    text = normalize_indexed_text(segment)
    text = re.sub(r'^[\s;,\-/]+', '', text)
    text = re.sub(r'\s+', ' ', text).strip()

    # Limpieza suave de conectores al inicio
    text = re.sub(r'^(?:and\s+)?(?:its\s+)?', '', text, flags=re.IGNORECASE).strip()

    return text or None


def clean_indexed_code_segment(segment, code_type):
    if segment is None:
        return None

    text = normalize_indexed_text(segment)
    text = re.sub(r'^[\s/;,]+', '', text).strip()

    if not text:
        return None

    # Si el original dice explícitamente "-" o variantes solo con guiones/espacios,
    # eso significa "sin dato" y NO se debe heredar
    if re.fullmatch(r'[-\s]+', text):
        return EXPLICIT_NULL

    cleaned = split_codes_to_list(text, code_type)

    if cleaned is pd.NA:
        return None

    if isinstance(cleaned, list):
        cleaned = [x for x in cleaned if x is not None]
        if not cleaned:
            return None
        return cleaned

    if isinstance(cleaned, str):
        return cleaned

    return None

def extract_indexed_names(text):
    text = normalize_indexed_text(text)
    if not text:
        return {}

    matches = list(STRUCTURAL_REF_PATTERN.finditer(text))
    if len(matches) < 2:
        return {}

    result = {}
    prev_end = 0
    last_ref = None

    for match in matches:
        ref = int(match.group(1))
        segment = text[prev_end:match.start()]
        cleaned = clean_indexed_name_segment(segment)

        if cleaned:
            append_unique(result, ref, cleaned)

        prev_end = match.end()
        last_ref = ref

    # Cola final: se la pegamos al último índice si existe
    tail = clean_indexed_name_segment(text[prev_end:])
    if tail and last_ref is not None:
        if last_ref not in result:
            result[last_ref] = [tail]
        else:
            result[last_ref][-1] = f"{result[last_ref][-1]} {tail}".strip()

    return {ref: collapse_single_or_list(values) for ref, values in result.items()}

def extract_indexed_codes(text, code_type):
    text = normalize_indexed_text(text)
    if not text:
        return {}

    matches = list(STRUCTURAL_REF_PATTERN.finditer(text))
    if len(matches) < 2:
        return {}

    result = {}
    prev_end = 0
    last_cleaned = None

    for match in matches:
        ref = int(match.group(1))
        segment = text[prev_end:match.start()]
        cleaned = clean_indexed_code_segment(segment, code_type)

        # Si hay "-" explícito, es null y NO se hereda
        if cleaned == EXPLICIT_NULL:
            prev_end = match.end()
            continue

        # Caso tipo: "221-470-5 [2] [3]" -> [3] hereda el valor anterior
        # solo si de verdad no había valor explícito
        if cleaned is None:
            if last_cleaned is not None and re.fullmatch(r'[\s/;,]*', segment or ''):
                cleaned = last_cleaned

        if cleaned is not None:
            append_unique(result, ref, cleaned)
            last_cleaned = cleaned

        prev_end = match.end()

    return {ref: collapse_single_or_list(values) for ref, values in result.items()}

def complete_indexed_codes(text, code_type, existing_map, expected_refs):
    text = normalize_indexed_text(text)
    if not text or not expected_refs:
        return existing_map

    matches = list(STRUCTURAL_REF_PATTERN.finditer(text))
    if not matches:
        return existing_map

    # Copiamos lo ya detectado
    result = {}
    for ref, value in existing_map.items():
        if value is None:
            continue
        if isinstance(value, list):
            result[ref] = value[:]
        else:
            result[ref] = [value]

    # Caso importante: solo hay una referencia explícita, ej. "205-282-0 [1] / -"
    if len(matches) == 1:
        ref = int(matches[0].group(1))
        segment = text[:matches[0].start()]
        cleaned = clean_indexed_code_segment(segment, code_type)

        if cleaned not in (None, EXPLICIT_NULL):
            append_unique(result, ref, cleaned)

    # Intentar completar refs posteriores con la cola final
    last_ref = int(matches[-1].group(1))
    tail = text[matches[-1].end():]

    remaining_refs = [ref for ref in expected_refs if ref > last_ref and ref not in result]

    if tail.strip() and remaining_refs:
        chunks = [c.strip() for c in re.split(r'[\/;,\n]+', tail) if c.strip()]

        for ref, chunk in zip(remaining_refs, chunks):
            cleaned = clean_indexed_code_segment(chunk, code_type)

            # "-" explícito => null, no se añade nada
            if cleaned == EXPLICIT_NULL:
                continue

            if cleaned is not None:
                append_unique(result, ref, cleaned)

    return {ref: collapse_single_or_list(values) for ref, values in result.items()}

def build_substances_indexed(row):
    if not classify_indexed_row(row):
        return None

    chem_map = extract_indexed_names(row.get('chemical_name_inn'))
    cas_map = extract_indexed_codes(row.get('cas_number'), 'cas')
    ec_map = extract_indexed_codes(row.get('ec_number'), 'ec')

    # Refs esperadas a partir de lo que sí está bien indexado
    refs = sorted(set(chem_map.keys()) | set(cas_map.keys()) | set(ec_map.keys()))

    if len(refs) < 2:
        return None

    # Completar casos tipo "205-282-0 [1] / -" o similares
    cas_map = complete_indexed_codes(row.get('cas_number'), 'cas', cas_map, refs)
    ec_map = complete_indexed_codes(row.get('ec_number'), 'ec', ec_map, refs)

    # Recalcular refs por si se recuperó alguna
    refs = sorted(set(chem_map.keys()) | set(cas_map.keys()) | set(ec_map.keys()))

    substances = []

    for ref in refs:
        item = {
            'ref': ref,
            'chemical_name_inn': chem_map.get(ref),
            'cas_number': cas_map.get(ref),
            'ec_number': ec_map.get(ref)
        }

        if any(item[k] is not None for k in ['chemical_name_inn', 'cas_number', 'ec_number']):
            substances.append(item)

    return substances if substances else None

def normalizar_saltos_texto(texto, campo=None):
    if pd.isna(texto):
        return texto

    texto = str(texto)

    # Normalizar saltos reales
    texto = texto.replace('\r\n', '\n').replace('\r', '\n')

    # RAG-friendly:
    # - chemical_name_inn: espacio
    # - sccs_opinions: separador suave
    # - resto: espacio
    if campo == 'chemical_name_inn':
        texto = re.sub(r'(\\n|\n)+', ' ', texto)
    elif campo == 'sccs_opinions':
        texto = re.sub(r'(\\n|\n)+', ' ; ', texto)
        texto = re.sub(r'\s*;\s*', ' ; ', texto)
    else:
        texto = re.sub(r'(\\n|\n)+', ' ', texto)

    # Compactar espacios
    texto = re.sub(r'\s+', ' ', texto).strip()

    return texto


def normalizar_saltos_objeto(valor, campo=None):
    if isinstance(valor, dict):
        return {k: normalizar_saltos_objeto(v, k) for k, v in valor.items()}
    elif isinstance(valor, list):
        return [normalizar_saltos_objeto(v, campo) for v in valor]
    elif isinstance(valor, str):
        return normalizar_saltos_texto(valor, campo)
    else:
        return valor

# Detectar filas realmente indexadas antes de limpiar CAS y EC
indexed_mask = df.apply(classify_indexed_row, axis=1)
simple_mask = ~indexed_mask

# 1) identified_substances -> lista (ya lo tenías)
if 'identified_substances' in df.columns:
    df['identified_substances'] = df['identified_substances'].apply(split_newlines_to_list)

# 2) cmr -> lista de motivos (puede venir con "\n")
if 'cmr' in df.columns:
    df['cmr'] = df['cmr'].apply(split_newlines_to_list)

# 3) cas_number -> lista solo en filas simples
if 'cas_number' in df.columns:
    df.loc[simple_mask, 'cas_number'] = df.loc[simple_mask, 'cas_number'].apply(
        lambda x: split_codes_to_list(x, 'cas')
    )

# 4) ec_number -> lista solo en filas simples
if 'ec_number' in df.columns:
    df.loc[simple_mask, 'ec_number'] = df.loc[simple_mask, 'ec_number'].apply(
        lambda x: split_codes_to_list(x, 'ec')
    )

# 5) substances_indexed -> rellenar solo en filas indexadas
df.loc[indexed_mask, 'substances_indexed'] = df.loc[indexed_mask].apply(
    build_substances_indexed,
    axis=1)

# 6) Normalizar saltos de línea después de construir substances_indexed
for col in df.columns:
    df[col] = df[col].apply(lambda x: normalizar_saltos_objeto(x, col))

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


def filter_code_string_by_refs(code_string, allowed_refs):
    """
    Filtra un string de códigos tipo '123-45 [1]; 678-90 [2]' 
    para que solo queden las referencias permitidas en este trozo.
    """
    if pd.isna(code_string) or not isinstance(code_string, str):
        return code_string
    
    # Buscamos patrones: CÓDIGO [REF]
    parts = code_string.split(';')
    filtered_parts = []
    for p in parts:
        match = re.search(r'\[(\d+)\]', p)
        if match:
            ref_num = int(match.group(1))
            if ref_num in allowed_refs:
                filtered_parts.append(p.strip())
        else:
            # Si no tiene [ref], lo dejamos (podría ser un código general)
            filtered_parts.append(p.strip())
            
    return " ; ".join(filtered_parts) if filtered_parts else None

def segmentar_dataframe(df_original, tamano_bloque=20):
    nuevas_filas = []
    
    for _, row in df_original.iterrows():
        # Detectamos si es un registro pesado (Benceno o Petróleos)
        indexed = row.get('substances_indexed')
        identified = row.get('identified_substances')
        
        # Caso A: Tiene lista indexada larga
        if isinstance(indexed, list) and len(indexed) > tamano_bloque:
            num_partes = math.ceil(len(indexed) / tamano_bloque)
            for i in range(num_partes):
                chunk = row.copy()
                sub_lista = indexed[i*tamano_bloque : (i+1)*tamano_bloque]
                chunk['substances_indexed'] = sub_lista
                chunk['chemical_name_inn'] = f"{row['chemical_name_inn']} (Part {i+1}/{num_partes})"
                nuevas_filas.append(chunk)
                
        # Caso B: Tiene lista de sustancias identificadas larga
        elif isinstance(identified, list) and len(identified) > tamano_bloque:
            num_partes = math.ceil(len(identified) / tamano_bloque)
            for i in range(num_partes):
                chunk = row.copy()
                sub_lista = identified[i*tamano_bloque : (i+1)*tamano_bloque]
                chunk['identified_substances'] = sub_lista
                chunk['chemical_name_inn'] = f"{row['chemical_name_inn']} (Part {i+1}/{num_partes})"
                nuevas_filas.append(chunk)
        
        # Caso C: Registro normal
        else:
            nuevas_filas.append(row)
            
    return pd.DataFrame(nuevas_filas)

# Ejecutamos la transformación
df_final = segmentar_dataframe(df)

# --- GUARDADO EN JSONL (CORRIGIENDO EL ESCAPE DE BARRAS) ---

archivo_salida = 'C:/Users/Pepe/Desktop/codigos TFG/formar BDs/Annex2_RAG_Ready.jsonl'

json_str = df_final.to_json(orient='records', lines=True, force_ascii=False)

with open(archivo_salida, 'w', encoding='utf-8') as f:
    f.write(json_str.replace(r'\/', '/'))

print(f"Archivo RAG-friendly guardado en: {archivo_salida}")
