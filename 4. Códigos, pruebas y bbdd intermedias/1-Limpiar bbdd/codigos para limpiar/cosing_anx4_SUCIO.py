import pandas as pd
import re
import json

# Cargar el archivo Excel original
archivo_entrada = 'C:/Users/Pepe/Desktop/codigos TFG/formar BDs/Annex4.xlsx'
df = pd.read_excel(archivo_entrada, header=None)

# Eliminar las primeras 7 filas (índices 0-7)
df = df.drop(index=range(8))

# Asignar los nuevos nombres de columna
nombres_columnas = [
    'reference_number', 'chemical_name_inn', 'color_index_id_common_ingredient_name',
    'cas_number', 'ec_number', 'color', 'product_type_body_parts',
    'max_concentration_ready', 'other_info', 'warnings_text',
    'regulation', 'other_directives_regulations', 'sccs_opinions',
    'chemical_iupac_name', 'identified_substances', 'cmr', 'update_date'
]
df.columns = nombres_columnas

# Añadir columna regulation_class y filtrar columnas innecesarias
df['regulation_class'] = 'COLOUR_PRODUCT'
columnas_a_eliminar = [
    'reference_number', 'regulation', 'other_directives_regulations',
    'cmr', 'update_date', 'sccs_opinions', 'other_info', 'product_type_body_parts', 'chemical_iupac_name'
]
df = df.drop(columns=columnas_a_eliminar, errors='ignore')

# --- FUNCIONES DE LIMPIEZA ---

def clean_text_and_lists(value):
    """
    Limpia espacios, elimina saltos de línea y convierte separadores (;) en listas.
    """
    if pd.isna(value) or str(value).strip().lower() in ['-', '--', 'null', '']:
        return None
    
    # Convertir a string y limpiar espacios extremos
    text = str(value).strip()
    
    # Reemplazar saltos de línea por espacios (para evitar el ruido \n)
    text = text.replace('\r', ' ').replace('\n', ' ')
    
    # Normalizar múltiples espacios a uno solo
    text = re.sub(r'\s+', ' ', text)
    
    # Si contiene ';', lo convertimos en una lista de elementos limpios
    if ';' in text:
        parts = [p.strip() for p in text.split(';') if p.strip()]
        return parts if parts else None
    
    return text

# --- APLICAR LIMPIEZA A TODAS LAS COLUMNAS ---

# Aplicamos la limpieza a todas las columnas excepto 'regulation_class'
cols_to_fix = [c for c in df.columns if c != 'regulation_class']

for col in cols_to_fix:
    df[col] = df[col].apply(clean_text_and_lists)

# Eliminar filas que hayan quedado completamente vacías tras la limpieza
df = df.dropna(how='all', subset=cols_to_fix)

# --- EXPORTACIÓN ---

archivo_salida = 'C:/Users/Pepe/Desktop/codigos TFG/formar BDs/Annex_4_RAG.jsonl'

# Usamos orient='records' y lines=True para formato RAG estándar
# Usamos default_handler=str para manejar posibles errores de serialización
df.to_json(archivo_salida, orient='records', lines=True, force_ascii=False, date_format='iso')

print(f"Archivo RAG-friendly guardado y LIMPIO en: {archivo_salida}")