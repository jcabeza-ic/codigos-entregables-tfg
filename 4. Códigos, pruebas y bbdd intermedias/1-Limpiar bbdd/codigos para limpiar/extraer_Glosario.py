import json
from bs4 import BeautifulSoup
from collections import Counter

def find_duplicate_and_extract(html_file):
    with open(html_file, 'r', encoding='utf-8') as f:
        soup = BeautifulSoup(f, 'html.parser')

    all_names = []
    mapping = {} # Para rastrear qué IDs tiene cada nombre

    rows = soup.find_all('tr', class_='oj-table')
    
    for row in rows:
        cols = row.find_all('td', class_='oj-table')
        if len(cols) == 2:
            id_text = cols[0].get_text(strip=True)
            name_text = cols[1].get_text(strip=True).upper()
            
            if id_text.isdigit() and name_text != "COMMON INGREDIENT NAME":
                all_names.append(name_text)
                # Guardamos el ID asociado a ese nombre
                if name_text not in mapping:
                    mapping[name_text] = []
                mapping[name_text].append(id_text)

    # Buscamos duplicados usando Counter
    counts = Counter(all_names)
    duplicates = {name: mapping[name] for name, count in counts.items() if count > 1}

    print("--- LOG DE DUPLICADOS ENCONTRADOS ---")
    if not duplicates:
        print("No se encontraron nombres repetidos.")
    for name, ids in duplicates.items():
        print(f"Ingrediente: {name}")
        print(f"Aparece en los IDs: {', '.join(ids)}")
    print("-------------------------------------")
    
    # El set() final para tu JSON de trabajo
    unique_ingredients = sorted(list(set(all_names)))
    print(f"Total filas procesadas: {len(all_names)}")
    print(f"Total elementos únicos para el JSON: {len(unique_ingredients)}")

find_duplicate_and_extract('OJ_L_202501175_EN_TXT.html')