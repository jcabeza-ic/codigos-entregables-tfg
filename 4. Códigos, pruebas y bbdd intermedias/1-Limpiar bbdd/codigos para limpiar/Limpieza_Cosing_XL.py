import json
import re

SCALAR_NULLS = {"", "-", "N/A", "n/a", None}
LIST_JUNK = {"", "-", "N/A", "n/a", None}
EMPTY_SEPARATOR = "<empty>"

GENERIC_ARRAY_FIELDS = {
    "functionName",
    "annexNo",
    "maxConcentration",
    "wordingConditions",
    "sccsOpinion",
    "sccsOpinionUrls",
}

SCALAR_FIELDS = {
    "substanceId",
    "inciName",
    "chemicalDescription",
    "status",
    "commonGlossaryName",
    "phEurName",
    "link",
}


def clean_scalar(value):
    if value in SCALAR_NULLS:
        return None
    if isinstance(value, str):
        value = value.strip()
        return None if value in SCALAR_NULLS else value
    return value

def normalize_newlines_in_string(text):
    if not isinstance(text, str):
        return text

    # Sustituye cualquier salto de línea por espacio
    text = re.sub(r'[\r\n]+', ' ', text)

    # Colapsa espacios múltiples
    text = re.sub(r'\s+', ' ', text)

    return text.strip()


def normalize_newlines(obj):
    if isinstance(obj, dict):
        return {k: normalize_newlines(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [normalize_newlines(x) for x in obj]
    if isinstance(obj, str):
        return normalize_newlines_in_string(obj)
    return obj

def maybe_parse_json_string(value, max_depth=3):
    """
    Intenta parsear strings que realmente contienen JSON serializado.
    Ejemplos:
      "[]"
      "[[\"1B\",\"Carcinogenic\",\"\"]]"
    """
    result = value
    for _ in range(max_depth):
        if not isinstance(result, str):
            break

        s = result.strip()
        if not (
            (s.startswith("[") and s.endswith("]"))
            or (s.startswith("{") and s.endswith("}"))
        ):
            break

        try:
            result = json.loads(s)
        except json.JSONDecodeError:
            break

    return result


def dedupe_json_list(values):
    """
    Deduplica preservando orden, también para listas anidadas.
    """
    seen = set()
    out = []

    for v in values:
        key = json.dumps(v, ensure_ascii=False, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(v)

    return out


def clean_generic_array(values):
    if values is None:
        return []
    if not isinstance(values, list):
        return []

    cleaned = []
    for v in values:
        if isinstance(v, str):
            v = v.strip()

        if v in LIST_JUNK:
            continue

        cleaned.append(v)

    return dedupe_json_list(cleaned)


def clean_other_restrictions(values):
    """
    Usa <empty> como separador, pero devuelve lista simple de strings.
    Si entre separadores hubiera varios textos seguidos, los concatena.
    """
    if values is None:
        return []
    if not isinstance(values, list):
        return []

    blocks = []
    current_block = []

    for v in values:
        if isinstance(v, str):
            v = v.strip()

        if v in LIST_JUNK:
            continue

        if v == EMPTY_SEPARATOR:
            if current_block:
                block_text = " ".join(current_block).strip()
                if block_text:
                    blocks.append(block_text)
                current_block = []
            continue

        current_block.append(v)

    if current_block:
        block_text = " ".join(current_block).strip()
        if block_text:
            blocks.append(block_text)

    return dedupe_json_list(blocks)


def clean_classification(values):
    """
    Casos que resuelve:
      ["[]"]  -> []
      ["[[\"1B\",\"Carcinogenic\",\"\"],[\"1B\",\"Mutagenic\",\"\"]]"]
          ->
      [["1B", "Carcinogenic", None], ["1B", "Mutagenic", None]]

    Mantengo listas de listas para no inventar semántica todavía.
    """
    rows = []

    def collect(item):
        if item is None:
            return

        # Si viene string, primero limpiamos y quizá lo parseamos
        if isinstance(item, str):
            item = item.strip()

            if item in SCALAR_NULLS or item == "[]":
                return

            parsed = maybe_parse_json_string(item)

            # Si realmente era JSON serializado, seguimos procesando lo parseado
            if parsed is not item:
                collect(parsed)
                return

            # Si fuese un string normal suelto, lo guardamos como fila simple
            rows.append([item])
            return

        # Si viene lista, decidimos si es fila o contenedor de filas
        if isinstance(item, list):
            normalized = []

            for x in item:
                if isinstance(x, str):
                    x = x.strip()
                    if x in SCALAR_NULLS or x == "[]":
                        continue
                    x = maybe_parse_json_string(x)
                elif x is None:
                    continue

                normalized.append(x)

            if not normalized:
                return

            # Si todos los elementos son escalares, esto es una fila
            if all(not isinstance(x, (list, dict)) for x in normalized):
                row = [clean_scalar(x) for x in normalized]
                if any(v is not None for v in row):
                    rows.append(row)
                return

            # Si hay sublistas, seguimos bajando
            for x in normalized:
                collect(x)
            return

        # Si viene dict, lo dejamos como está pero limpiando escalares
        if isinstance(item, dict):
            cleaned = {}
            for k, v in item.items():
                if isinstance(v, (list, dict)):
                    cleaned[k] = v
                else:
                    cleaned[k] = clean_scalar(v)

            if cleaned:
                rows.append(cleaned)
            return

        # Cualquier otro escalar
        cleaned = clean_scalar(item)
        if cleaned is not None:
            rows.append([cleaned])

    collect(values)

    return dedupe_json_list(rows)


CAS_PATTERN = r'\d{2,7}-\d{2}-\d'
EC_PATTERN = r'\d{3}-\d{3}-\d'

def is_strictly_valid_code(text, pattern):
    """Verifica si el texto coincide con el formato, permitiendo cierta flexibilidad."""
    if not isinstance(text, str):
        return False
    # Limpiamos espacios por si acaso
    t = text.strip()
    
    if pattern == CAS_PATTERN:
        # CAS flexible: 2-7 dígitos, guion, 1-2 dígitos, guion, 1 dígito
        return bool(re.fullmatch(r'\d{2,7}-\d{1,2}-\d', t))
    
    if pattern == EC_PATTERN:
        # EC flexible: permite errores de un dígito arriba o abajo en los bloques
        return bool(re.fullmatch(r'\d{3,4}-\d{3,4}-\d{1,2}', t))
    
    return False

def final_format_polish(code_list, pattern_type):
    """
    Limpia espacios y mantiene cualquier código que tenga estructura 
    de identificador químico (números y guiones).
    """
    if not isinstance(code_list, list):
        return []
        
    polished = []
    for item in code_list:
        if not isinstance(item, str): continue
        
        # 1. ELIMINAR ESPACIOS INTERNOS (El objetivo principal)
        # Esto arregla "200- 123- 1" -> "200-123-1"
        clean_item = re.sub(r'\s+', '', item)
        
        # 2. VALIDACIÓN ULTRA-FLEXIBLE
        # Aceptamos cualquier cosa que:
        # - Tenga al menos 2 guiones (formato estándar CAS/EC/Index)
        # - O sea un fragmento de CAS razonable (al menos 5 dígitos y 1 guion)
        # - Y NO contenga letras (a menos que sea basura tipo 'N/A')
        
        has_min_structure = bool(re.search(r'\d+-\d+', clean_item))
        has_letters = bool(re.search(r'[a-zA-Z]', clean_item))
        
        # Mantenemos el código si parece químico y no es texto puro
        if has_min_structure and not has_letters:
            if clean_item not in polished:
                polished.append(clean_item)
        
        # Excepción para los códigos Index de la UE (pueden tener 3 guiones: 607-285-00-9)
        elif bool(re.fullmatch(r'\d{3}-\d{3}-\d{2}-\d', clean_item)):
            if clean_item not in polished:
                polished.append(clean_item)

    return polished

def has_protected_index_marker(text):
    if not isinstance(text, str):
        return False
    return bool(re.search(r'\[\s*\d+\s*\]|\(\s*\d+\s*\)', text))


def remove_word_parentheses_but_keep_index_like(text):
    """
    Elimina cualquier paréntesis que contenga letras.
    Conserva solo paréntesis puramente numéricos tipo (1), (12).
    """
    if not isinstance(text, str):
        return text

    def repl(match):
        inner = match.group(1).strip()

        # conservar solo índices numéricos
        if re.fullmatch(r'\d+', inner):
            return f"({inner})"

        # si hay cualquier letra dentro, eliminar el paréntesis entero
        if re.search(r'[A-Za-záéíóúÁÉÍÓÚñÑ]', inner):
            return ''

        # cualquier otro caso, conservar
        return f"({inner})"

    return re.sub(r'\(([^)]*)\)', repl, text)

def normalize_identifier_string(text, code_pattern):
    if not isinstance(text, str):
        return None

    s = text.strip()
    s = re.sub(r'\s+', ' ', s)

    # quitar prefijos basura al principio de token
    s = re.sub(r'^[\s/\-*,;]+', '', s)
    s = re.sub(r'[\s/\-*,;]+$', '', s)

    # nulos/placeholder -> basura
    if s in {"", "-", "—"}:
        return None
    if re.fullmatch(r'N\s*/\s*A', s, flags=re.IGNORECASE):
        return None
    if re.fullmatch(r'[-—\s/]+', s):
        return None

    # quitar palabras entre paréntesis, pero no índices tipo (1), (i), (II), etc.
    s = remove_word_parentheses_but_keep_index_like(s)

    # reparar espacios rotos solo dentro de un mismo código
    s = re.sub(r'(\d{2,7})-\s+(\d{2})-(\d)', r'\1-\2-\3', s)
    s = re.sub(r'(\d{3})-\s+(\d{3})-(\d)', r'\1-\2-\3', s)

    # si hay dos códigos válidos consecutivos separados solo por espacios, meter separador
    s = re.sub(rf'({code_pattern})\s+(?={code_pattern})', r'\1 / ', s)

    # si hay dos códigos válidos separados por " - ", meter separador
    s = re.sub(rf'({code_pattern})\s-\s(?={code_pattern})', r'\1 / ', s)
    s = re.sub(rf'({code_pattern})-(?={code_pattern})', r'\1 / ', s)
    s = re.sub(rf'({code_pattern})\s*-\s*(?={code_pattern})', r'\1 / ', s)

    # separar también cuando hay " - " entre dos fragmentos con pinta de identificador
    s = re.sub(r'(?<=\d)\s-\s(?=\d)', ' / ', s)

    # normalizar separadores múltiples a "/"
    s = re.sub(r'\s*---+\s*', ' / ', s)
    s = re.sub(r'\s*--\s*', ' / ', s)
    s = re.sub(r'\s*;\s*', ' / ', s)
    s = re.sub(r'\s*,\s*', ' / ', s)
    s = re.sub(r'\s*/\s*', ' / ', s)
    
    # limpiar espacios
    s = re.sub(r'\s+', ' ', s).strip(' /')

    # por si después de limpiar se ha quedado vacío o en puro placeholder
    if not s:
        return None
    if re.fullmatch(r'N\s*/\s*A', s, flags=re.IGNORECASE):
        return None
    if re.fullmatch(r'[-—\s/]+', s):
        return None

    return s


def split_identifier_string(text):
    if text is None:
        return []

    parts = [part.strip() for part in text.split(' / ') if part.strip()]

    cleaned = []
    for part in parts:
        part = part.strip()

        # quitar asterisco inicial
        part = re.sub(r'^\*+', '', part)

        # quitar basura de borde
        part = re.sub(r'^[\s/\-*,;]+', '', part)
        part = re.sub(r'[\s/\-*,;]+$', '', part)

        # fuera tokens sin dígitos
        if not re.search(r'\d', part):
            continue

        # placeholders residuales fuera
        if part in {"-", "—"}:
            continue
        if re.fullmatch(r'N\s*/?\s*A', part, flags=re.IGNORECASE):
            continue

        cleaned.append(part)

    return [p for p in cleaned if p]

def clean_record(rec):
    out = dict(rec)

    # 1. Limpieza de escalares
    for field in SCALAR_FIELDS:
        if field in out:
            if field == "substanceId":
                out[field] = None if out[field] in SCALAR_NULLS else str(out[field]).strip()
            else:
                out[field] = clean_scalar(out[field])
    
    # 2. Procesamiento inicial de CAS y EC (Convierte a lista)
    raw_cas = out.get("casNo")
    if has_protected_index_marker(raw_cas):
        out["casNo"] = [raw_cas] if isinstance(raw_cas, str) and raw_cas.strip() else []
    else:
        cleaned_cas = normalize_identifier_string(raw_cas, CAS_PATTERN)
        out["casNo"] = split_identifier_string(cleaned_cas)

    raw_ec = out.get("ecNo")
    if has_protected_index_marker(raw_ec):
        out["ecNo"] = [raw_ec] if isinstance(raw_ec, str) and raw_ec.strip() else []
    else:
        cleaned_ec = normalize_identifier_string(raw_ec, EC_PATTERN)
        out["ecNo"] = split_identifier_string(cleaned_ec)

    # 3. Arrays genéricos
    for field in GENERIC_ARRAY_FIELDS:
        if field in out:
            out[field] = clean_generic_array(out[field])

    # --- BLOQUE DE PULIDO FINAL CON LOGGING ---
    # Nota: No usamos has_protected_index_marker aquí porque out["casNo"] ya es lista.
    # La protección ya se aplicó arriba al decidir cómo llenar la lista.
    
    for label, field in [("CAS", "casNo"), ("EC", "ecNo")]:
        original_list = out.get(field, [])
        
        # Si la lista ya contiene índices protegidos [1], no la tocamos
        if not any(has_protected_index_marker(item) for item in original_list):
            # Ahora la función es agnóstica al patrón, solo busca "números con guiones"
            polished_list = final_format_polish(original_list, label)
            
            if polished_list != original_list:
                print(f"[LOG {label}] Reparado ID {out.get('substanceId', 'N/A')}: {original_list} -> {polished_list}")
                out[field] = polished_list

    # 4. Campos especiales
    out["otherRestrictions"] = clean_other_restrictions(out.get("otherRestrictions"))
    out["classification"] = clean_classification(out.get("classification"))
    out = normalize_newlines(out)
    return out


input_path = r'C:\Users\Pepe\Desktop\codigos TFG\formar BDs\BD_XL\cosing_dataset_unico_entero_axx_Y_NUMEROS_Y_GLOSARIO_+_ANEXOS_+_CaptruaVocalesConLetra_+_LetrasPrincipalesDe2_+_Varios.jsonl'
output_path = r'C:\Users\Pepe\Desktop\codigos TFG\formar BDs\BD_XL\cosing_XL_LIMPIO1.jsonl'

total = 0
written = 0
bad_lines = 0

with open(input_path, "r", encoding="utf-8") as fin, open(output_path, "w", encoding="utf-8") as fout:
    for line_num, line in enumerate(fin, start=1):
        line = line.strip()
        if not line:
            continue

        total += 1

        try:
            rec = json.loads(line)
        except json.JSONDecodeError as e:
            bad_lines += 1
            print(f"[Línea {line_num}] JSON inválido: {e}")
            continue

        rec = clean_record(rec)
        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        written += 1

print(f"Total leídas: {total}")
print(f"Total escritas: {written}")
print(f"Líneas inválidas: {bad_lines}")