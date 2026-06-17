from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

# Como este script va a estar en:
# C:\Users\Pepe\Desktop\codigos TFG\4- recuperacion nombres buenos
# usamos la carpeta donde vive este propio archivo.
BASE_DIR = Path(__file__).resolve().parent
GLOSSARY_PATH = BASE_DIR / 'glosario_cosing_limpio.json'
COSING_XL_PATH = BASE_DIR / 'cosing_XL_LIMPIO1.jsonl'
REGULATORY_PATH = BASE_DIR / 'rag_documents_regulatory.jsonl'
OUTPUT_CATALOGUE_PATH = BASE_DIR / 'ingredient_catalogue.json'
OUTPUT_REPORT_PATH = BASE_DIR / 'catalogue_report.json'

INCLUDE_XL_ONLY_ENTRIES = True


def normalise_text(value: Any) -> str:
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


def normalise_identifier(value: Any) -> str:
    if value is None:
        return ''
    text = str(value).strip().upper()
    text = text.replace(' ', '')
    return text


def ensure_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open('r', encoding='utf-8') as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f'JSONL inválido en {path}, línea {line_number}: {exc}') from exc
    return records


def compact_cosing_record(record: dict[str, Any]) -> dict[str, Any]:
    return {
        'substanceId': record.get('substanceId'),
        'inciName': record.get('inciName'),
        'casNo': ensure_list(record.get('casNo')),
        'ecNo': ensure_list(record.get('ecNo')),
        'functionName': ensure_list(record.get('functionName')),
        'annexNo': ensure_list(record.get('annexNo')),
        'otherRestrictions': ensure_list(record.get('otherRestrictions')),
        'chemicalDescription': record.get('chemicalDescription'),
        'status': record.get('status'),
        'commonGlossaryName': record.get('commonGlossaryName'),
        'maxConcentration': ensure_list(record.get('maxConcentration')),
        'wordingConditions': ensure_list(record.get('wordingConditions')),
        'sccsOpinion': ensure_list(record.get('sccsOpinion')),
        'sccsOpinionUrls': ensure_list(record.get('sccsOpinionUrls')),
        'classification': ensure_list(record.get('classification')),
        'phEurName': record.get('phEurName'),
        'link': record.get('link'),
    }


def compact_regulatory_record(record: dict[str, Any]) -> dict[str, Any]:
    metadata = record.get('metadata') or {}
    keep_metadata_keys = [
        'primary_name',
        'inci_names',
        'cas_numbers',
        'ec_numbers',
        'canonical_key',
        'regulation_class',
        'regulation_class_es',
        'annex_number',
        'jurisdiction',
        'regulation_ref',
        'has_use_conditions',
        'has_warnings',
        'has_concentration_limits',
        'professional_use_only',
        'requires_label_warning',
        'product_type_body_parts',
        'max_concentration_ready',
        'other_info',
        'warnings_text',
        'use_conditions',
        'global_safety_warnings',
        'global_label_warnings',
        'sccs_opinions',
        'cmr',
        'color',
        'color_index',
        'is_colorant',
        'is_uv_filter',
        'is_preservative',
        'source_line',
    ]
    return {
        'id': record.get('id'),
        'source_db': record.get('source_db'),
        'source_file': record.get('source_file'),
        'annex': record.get('annex'),
        'record_type': record.get('record_type'),
        'text': record.get('text'),
        'metadata': {key: metadata.get(key) for key in keep_metadata_keys if key in metadata},
    }


def regulatory_name_candidates(record: dict[str, Any]) -> list[str]:
    metadata = record.get('metadata') or {}
    candidates = []
    for key in ('inci_names', 'identified_substances', 'substances_indexed'):
        for item in ensure_list(metadata.get(key)):
            if isinstance(item, str):
                candidates.append(item)
            elif isinstance(item, dict):
                for possible_key in ('name', 'inci_name', 'primary_name'):
                    if item.get(possible_key):
                        candidates.append(item[possible_key])
    if metadata.get('primary_name'):
        candidates.append(metadata['primary_name'])
    return candidates


def add_unique_record(entry: dict[str, Any], key: str, record: dict[str, Any], id_key: str) -> None:
    existing_ids = entry.setdefault(f'_{key}_ids_seen', set())
    record_id = record.get(id_key) or json.dumps(record, sort_keys=True, ensure_ascii=False)
    if record_id not in existing_ids:
        entry[key].append(record)
        existing_ids.add(record_id)


def finalise_entry(entry: dict[str, Any]) -> None:
    entry.pop('_cosing_records_ids_seen', None)
    entry.pop('_regulatory_records_ids_seen', None)
    entry['has_cosing'] = bool(entry.get('cosing_records'))
    entry['has_regulatory'] = bool(entry.get('regulatory_records'))
    functions = set()
    annexes = set()
    cas_numbers = set()
    ec_numbers = set()
    classifications = []
    classifications_seen = set()
    for record in entry.get('cosing_records', []):
        for value in ensure_list(record.get('functionName')):
            if value:
                functions.add(str(value))
        for value in ensure_list(record.get('annexNo')):
            if value:
                annexes.add(str(value))
        for value in ensure_list(record.get('casNo')):
            if value:
                cas_numbers.add(str(value))
        for value in ensure_list(record.get('ecNo')):
            if value:
                ec_numbers.add(str(value))
        for value in ensure_list(record.get('classification')):
            marker = json.dumps(value, sort_keys=True, ensure_ascii=False)
            if marker not in classifications_seen:
                classifications.append(value)
                classifications_seen.add(marker)
    for record in entry.get('regulatory_records', []):
        metadata = record.get('metadata') or {}
        for value in ensure_list(metadata.get('cas_numbers')):
            if value:
                cas_numbers.add(str(value))
        for value in ensure_list(metadata.get('ec_numbers')):
            if value:
                ec_numbers.add(str(value))
        annex = metadata.get('annex_number') or record.get('annex')
        if annex:
            annexes.add(str(annex))
    entry['functions'] = sorted(functions)
    entry['annexes'] = sorted(annexes)
    entry['cas_numbers'] = sorted(cas_numbers)
    entry['ec_numbers'] = sorted(ec_numbers)
    entry['classifications'] = classifications


def build_catalogue() -> tuple[dict[str, Any], dict[str, Any]]:
    print('Cargando glosario...')
    with GLOSSARY_PATH.open('r', encoding='utf-8') as f:
        glossary = json.load(f)
    if not isinstance(glossary, list):
        raise TypeError('El glosario debe ser una lista JSON de nombres INCI.')
    print('Cargando CosIng XL...')
    cosing_records = load_jsonl(COSING_XL_PATH)
    print('Cargando documentos regulatorios...')
    regulatory_records = load_jsonl(REGULATORY_PATH)

    catalogue: dict[str, Any] = {}
    for raw_name in glossary:
        norm = normalise_text(raw_name)
        if not norm:
            continue
        if norm not in catalogue:
            catalogue[norm] = {
                'canonical_inci': str(raw_name),
                'normalised_name': norm,
                'glossary_names': [],
                'in_glossary': True,
                'cosing_records': [],
                'regulatory_records': [],
            }
        if str(raw_name) not in catalogue[norm]['glossary_names']:
            catalogue[norm]['glossary_names'].append(str(raw_name))

    xl_norms = set()
    cas_to_norms: dict[str, set[str]] = defaultdict(set)
    ec_to_norms: dict[str, set[str]] = defaultdict(set)

    print('Cruzando CosIng XL con el glosario...')
    for record in cosing_records:
        inci_name = record.get('inciName')
        norm = normalise_text(inci_name)
        if not norm:
            continue
        xl_norms.add(norm)
        if norm not in catalogue and INCLUDE_XL_ONLY_ENTRIES:
            catalogue[norm] = {
                'canonical_inci': str(inci_name),
                'normalised_name': norm,
                'glossary_names': [],
                'in_glossary': False,
                'cosing_records': [],
                'regulatory_records': [],
            }
        if norm in catalogue:
            compact = compact_cosing_record(record)
            add_unique_record(catalogue[norm], 'cosing_records', compact, 'substanceId')
            for cas in ensure_list(record.get('casNo')):
                cas_norm = normalise_identifier(cas)
                if cas_norm:
                    cas_to_norms[cas_norm].add(norm)
            for ec in ensure_list(record.get('ecNo')):
                ec_norm = normalise_identifier(ec)
                if ec_norm:
                    ec_to_norms[ec_norm].add(norm)

    print('Cruzando documentos regulatorios por nombre, CAS y EC...')
    regulatory_matched_norms = set()
    for record in regulatory_records:
        matched_norms = set()
        metadata = record.get('metadata') or {}

        for name in regulatory_name_candidates(record):
            norm = normalise_text(name)
            if norm in catalogue:
                matched_norms.add(norm)

        for cas in ensure_list(metadata.get('cas_numbers')):
            matched_norms.update(cas_to_norms.get(normalise_identifier(cas), set()))
        for ec in ensure_list(metadata.get('ec_numbers')):
            matched_norms.update(ec_to_norms.get(normalise_identifier(ec), set()))

        if not matched_norms:
            continue
        compact = compact_regulatory_record(record)
        for norm in matched_norms:
            add_unique_record(catalogue[norm], 'regulatory_records', compact, 'id')
            regulatory_matched_norms.add(norm)

    for entry in catalogue.values():
        entry['glossary_names'] = sorted(entry.get('glossary_names', []))
        finalise_entry(entry)

    glossary_norms = {normalise_text(name) for name in glossary if normalise_text(name)}
    missing_glossary_in_cosing = sorted(
        catalogue[norm]['canonical_inci']
        for norm in glossary_norms
        if norm not in xl_norms
    )
    xl_only_norms = sorted(xl_norms - glossary_norms)

    report = {
        'paths': {
            'glossary': str(GLOSSARY_PATH),
            'cosing_xl': str(COSING_XL_PATH),
            'regulatory': str(REGULATORY_PATH),
            'catalogue_output': str(OUTPUT_CATALOGUE_PATH),
            'report_output': str(OUTPUT_REPORT_PATH),
        },
        'total_glossary_terms': len(glossary),
        'unique_glossary_normalised': len(glossary_norms),
        'total_cosing_records': len(cosing_records),
        'unique_cosing_inci_normalised': len(xl_norms),
        'total_regulatory_docs': len(regulatory_records),
        'catalogue_entries_total': len(catalogue),
        'catalogue_entries_from_glossary': sum(1 for e in catalogue.values() if e.get('in_glossary')),
        'catalogue_entries_xl_only': sum(1 for e in catalogue.values() if not e.get('in_glossary')),
        'glossary_entries_with_cosing': sum(1 for norm in glossary_norms if catalogue.get(norm, {}).get('has_cosing')),
        'glossary_entries_with_regulatory': sum(1 for norm in glossary_norms if catalogue.get(norm, {}).get('has_regulatory')),
        'missing_glossary_in_cosing_count': len(missing_glossary_in_cosing),
        'missing_glossary_in_cosing': missing_glossary_in_cosing,
        'xl_only_count': len(xl_only_norms),
        'xl_only_sample': [catalogue[norm]['canonical_inci'] for norm in xl_only_norms[:100] if norm in catalogue],
    }

    return catalogue, report


def main() -> None:
    OUTPUT_CATALOGUE_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    catalogue, report = build_catalogue()
    print('Guardando catálogo...')
    with OUTPUT_CATALOGUE_PATH.open('w', encoding='utf-8') as f:
        json.dump(catalogue, f, ensure_ascii=False, indent=2)
    print('Guardando informe...')
    with OUTPUT_REPORT_PATH.open('w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print('\nHecho.')
    print(f"Catálogo: {OUTPUT_CATALOGUE_PATH}")
    print(f"Informe:  {OUTPUT_REPORT_PATH}")
    print(f"Entradas catálogo: {report['catalogue_entries_total']}")
    print(f"Glosario con CosIng: {report['glossary_entries_with_cosing']} / {report['unique_glossary_normalised']}")
    print(f"Glosario con regulatory: {report['glossary_entries_with_regulatory']} / {report['unique_glossary_normalised']}")
    print(f"Faltan en CosIng: {report['missing_glossary_in_cosing_count']}")


if __name__ == '__main__':
    main()
