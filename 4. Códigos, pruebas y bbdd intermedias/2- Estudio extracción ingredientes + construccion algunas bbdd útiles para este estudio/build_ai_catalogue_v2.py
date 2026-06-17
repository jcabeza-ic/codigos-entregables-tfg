from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

BASE_DIR = Path(__file__).resolve().parent

INPUT_XL_PATH = BASE_DIR / "cosing_XL_LIMPIO1.jsonl"
INPUT_ANNEXES_PATH = BASE_DIR / "anexos_unificados.jsonl"
OUTPUT_AI_CATALOGUE_PATH = BASE_DIR / "ai_ingredient_catalogue.jsonl"
OUTPUT_REPORT_PATH = BASE_DIR / "ai_ingredient_catalogue_report.json"

EMPTY_STRINGS = {"", "none", "null", "nan", "n/a", "na", "-"}

# Campos típicos que pueden contener nombres químicos/INCI en bases estructuradas.
NAME_KEYS = (
    "inciName",
    "inci_name",
    "INCI name",
    "INCI Name",
    "inci",
    "commonGlossaryName",
    "common_glossary_name",
    "primary_name",
    "primaryName",
    "chemicalName",
    "chemical_name",
    "chemicalDescription",
    "chemical_description",
    "Chemical name or INN",
    "chemical_name_or_inn",
    "name",
    "substanceName",
    "substance_name",
)

CAS_KEYS = (
    "casNo",
    "cas_numbers",
    "cas_number",
    "CAS number",
    "CAS No",
    "cas",
)

EC_KEYS = (
    "ecNo",
    "ec_numbers",
    "ec_number",
    "EC number",
    "EC No",
    "ec",
)


def is_empty(value: Any) -> bool:
    """Devuelve True si el valor no aporta información real."""
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in EMPTY_STRINGS
    if isinstance(value, (list, tuple, set)):
        return all(is_empty(item) for item in value)
    if isinstance(value, dict):
        return all(is_empty(item) for item in value.values())
    return False


def clean_empty(value: Any) -> Any:
    """Elimina recursivamente campos vacíos, manteniendo todo lo no vacío."""
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            if isinstance(key, str) and key.startswith("_"):
                continue
            cleaned_item = clean_empty(item)
            if not is_empty(cleaned_item):
                cleaned[str(key)] = cleaned_item
        return cleaned

    if isinstance(value, list):
        cleaned_list = []
        seen = set()
        for item in value:
            cleaned_item = clean_empty(item)
            if is_empty(cleaned_item):
                continue
            marker = json.dumps(cleaned_item, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            if marker in seen:
                continue
            seen.add(marker)
            cleaned_list.append(cleaned_item)
        return cleaned_list

    if isinstance(value, tuple):
        return clean_empty(list(value))

    if isinstance(value, set):
        return clean_empty(sorted(value, key=lambda item: str(item)))

    if isinstance(value, str):
        return value.strip()

    return value


def ensure_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, set):
        return sorted(value, key=lambda item: str(item))
    return [value]


def unique(values: Iterable[Any]) -> list[Any]:
    out = []
    seen = set()
    for value in values:
        if is_empty(value):
            continue
        marker = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        if marker in seen:
            continue
        seen.add(marker)
        out.append(value)
    return out


def normalise_for_lookup(text: Any) -> str:
    """Clave técnica para cruzar nombres. No está pensada para Gemini/frontend."""
    if text is None:
        return ""
    text = str(text).upper()
    text = text.replace("&", " AND ")
    text = re.sub(r"[^A-Z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_json_or_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"No encuentro el fichero: {path}")

    if "rag_documents_regulatory" in path.name.lower():
        raise ValueError(
            "Este script NO debe leer rag_documents_regulatory.jsonl. "
            "Usa la base estructurada anexos_unificados.jsonl."
        )

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        first_non_space = ""
        while True:
            char = f.read(1)
            if not char:
                break
            if not char.isspace():
                first_non_space = char
                break
        f.seek(0)

        if first_non_space == "[":
            data = json.load(f)
            if not isinstance(data, list):
                raise TypeError(f"{path.name} debe ser una lista JSON o JSONL.")
            for item in data:
                if isinstance(item, dict):
                    records.append(item)
        else:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Error leyendo {path.name} línea {line_no}: {exc}") from exc
                if isinstance(item, dict):
                    records.append(item)

    return records


def collect_values(record: dict[str, Any], keys: Iterable[str]) -> list[str]:
    values: list[str] = []
    for key in keys:
        if key not in record:
            continue
        for value in ensure_list(record.get(key)):
            if is_empty(value):
                continue
            values.append(str(value).strip())
    return unique(values)


def get_names(record: dict[str, Any]) -> list[str]:
    return collect_values(record, NAME_KEYS)


def get_cas(record: dict[str, Any]) -> list[str]:
    return collect_values(record, CAS_KEYS)


def get_ec(record: dict[str, Any]) -> list[str]:
    return collect_values(record, EC_KEYS)


def canonical_from_xl(record: dict[str, Any], fallback: str) -> str:
    names = collect_values(record, ("inciName", "inci_name", "INCI name", "INCI Name"))
    if names:
        return names[0].upper() if names[0].isupper() else names[0]
    names = get_names(record)
    if names:
        return names[0]
    return fallback


def canonical_from_annex(record: dict[str, Any], fallback: str) -> str:
    names = get_names(record)
    if names:
        return names[0]
    cas = get_cas(record)
    if cas:
        return cas[0]
    ec = get_ec(record)
    if ec:
        return ec[0]
    return fallback


def add_to_index(index: dict[str, set[str]], key: str, catalogue_key: str) -> None:
    key = str(key).strip()
    if key:
        index[key].add(catalogue_key)


def make_empty_record(canonical: str) -> dict[str, Any]:
    return {
        "canonical_inci": canonical,
        "normalised_name": normalise_for_lookup(canonical),
        "sources": {},
    }


def build_catalogue_from_sources(
    xl_records: list[dict[str, Any]],
    annex_records: list[dict[str, Any]],
    *,
    include_regulatory_only: bool = True,
) -> dict[str, dict[str, Any]]:
    """
    Construye ai_ingredient_catalogue.jsonl usando SOLO:
    - cosing_XL_LIMPIO1.jsonl
    - anexos_unificados.jsonl

    No usa ingredient_catalogue.json ni rag_documents_regulatory.jsonl.
    """
    catalogue: dict[str, dict[str, Any]] = {}
    name_index: dict[str, set[str]] = defaultdict(set)
    cas_index: dict[str, set[str]] = defaultdict(set)
    ec_index: dict[str, set[str]] = defaultdict(set)

    # 1) Base principal: CosIng XL.
    for idx, raw in enumerate(xl_records):
        record = clean_empty(raw)
        if is_empty(record):
            continue

        canonical = canonical_from_xl(record, fallback=f"XL_RECORD_{idx}")
        key = normalise_for_lookup(canonical)
        if not key:
            key = f"XL_RECORD_{idx}"

        entry = catalogue.setdefault(key, make_empty_record(canonical))
        entry["canonical_inci"] = entry.get("canonical_inci") or canonical
        entry["normalised_name"] = key
        entry.setdefault("sources", {}).setdefault("cosing_xl", []).append(record)

        for name in get_names(record):
            add_to_index(name_index, normalise_for_lookup(name), key)
        for cas in get_cas(record):
            add_to_index(cas_index, cas, key)
        for ec in get_ec(record):
            add_to_index(ec_index, ec, key)

    # 2) Anexos/regulatoria estructurada: unir por nombre, CAS o EC.
    for idx, raw in enumerate(annex_records):
        record = clean_empty(raw)
        if is_empty(record):
            continue

        matched_keys: set[str] = set()

        for name in get_names(record):
            matched_keys.update(name_index.get(normalise_for_lookup(name), set()))

        for cas in get_cas(record):
            matched_keys.update(cas_index.get(cas, set()))

        for ec in get_ec(record):
            matched_keys.update(ec_index.get(ec, set()))

        if not matched_keys and include_regulatory_only:
            canonical = canonical_from_annex(record, fallback=f"ANNEX_RECORD_{idx}")
            key = normalise_for_lookup(canonical) or f"ANNEX_RECORD_{idx}"
            matched_keys.add(key)
            catalogue.setdefault(key, make_empty_record(canonical))

        for key in sorted(matched_keys):
            entry = catalogue.setdefault(key, make_empty_record(key))
            entry.setdefault("sources", {}).setdefault("regulatory", []).append(record)

            # Añadimos los índices de los regulatory-only por si luego aparece otro registro coincidente.
            for name in get_names(record):
                add_to_index(name_index, normalise_for_lookup(name), key)
            for cas in get_cas(record):
                add_to_index(cas_index, cas, key)
            for ec in get_ec(record):
                add_to_index(ec_index, ec, key)

    # 3) Limpieza final + source_presence.
    final_catalogue: dict[str, dict[str, Any]] = {}
    for key, entry in catalogue.items():
        sources = entry.get("sources") or {}
        source_presence = {
            "has_cosing_xl": bool(sources.get("cosing_xl")),
            "has_regulatory": bool(sources.get("regulatory")),
        }
        clean_entry = clean_empty(
            {
                "canonical_inci": entry.get("canonical_inci"),
                "normalised_name": entry.get("normalised_name") or key,
                "source_presence": source_presence,
                "sources": sources,
            }
        )
        final_catalogue[key] = clean_entry

    return final_catalogue


def write_jsonl(records: Iterable[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def build_report(
    catalogue: dict[str, dict[str, Any]],
    xl_path: Path,
    annexes_path: Path,
    output_path: Path,
    xl_count: int,
    annex_count: int,
) -> dict[str, Any]:
    records = list(catalogue.values())
    with_xl = sum(1 for r in records if (r.get("source_presence") or {}).get("has_cosing_xl"))
    with_reg = sum(1 for r in records if (r.get("source_presence") or {}).get("has_regulatory"))
    return {
        "input_sources": {
            "cosing_xl": str(xl_path),
            "regulatory_annexes": str(annexes_path),
            "explicitly_not_used": "rag_documents_regulatory.jsonl",
        },
        "output_ai_catalogue": str(output_path),
        "input_records": {
            "cosing_xl": xl_count,
            "regulatory_annexes": annex_count,
        },
        "total_records": len(records),
        "with_cosing_xl": with_xl,
        "with_regulatory": with_reg,
        "xl_only": sum(
            1 for r in records
            if (r.get("source_presence") or {}).get("has_cosing_xl")
            and not (r.get("source_presence") or {}).get("has_regulatory")
        ),
        "xl_and_regulatory": sum(
            1 for r in records
            if (r.get("source_presence") or {}).get("has_cosing_xl")
            and (r.get("source_presence") or {}).get("has_regulatory")
        ),
        "regulatory_only": sum(
            1 for r in records
            if not (r.get("source_presence") or {}).get("has_cosing_xl")
            and (r.get("source_presence") or {}).get("has_regulatory")
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Genera ai_ingredient_catalogue.jsonl usando SOLO CosIng XL limpio "
            "y anexos_unificados, sin usar rag_documents_regulatory."
        )
    )
    parser.add_argument("--xl", default=str(INPUT_XL_PATH), help="Ruta a cosing_XL_LIMPIO1.jsonl")
    parser.add_argument("--annexes", default=str(INPUT_ANNEXES_PATH), help="Ruta a anexos_unificados.jsonl")
    parser.add_argument("--output", default=str(OUTPUT_AI_CATALOGUE_PATH), help="Salida JSONL compacta")
    parser.add_argument("--report", default=str(OUTPUT_REPORT_PATH), help="Informe JSON")
    parser.add_argument(
        "--skip-regulatory-only",
        action="store_true",
        help="No exporta registros que estén solo en anexos y no crucen con CosIng XL",
    )
    args = parser.parse_args()

    xl_path = Path(args.xl)
    annexes_path = Path(args.annexes)
    output_path = Path(args.output)
    report_path = Path(args.report)

    print("Cargando CosIng XL limpio...")
    xl_records = load_json_or_jsonl(xl_path)

    print("Cargando anexos unificados...")
    annex_records = load_json_or_jsonl(annexes_path)

    print("Construyendo catálogo compacto para IA...")
    catalogue = build_catalogue_from_sources(
        xl_records,
        annex_records,
        include_regulatory_only=not args.skip_regulatory_only,
    )

    records = [catalogue[key] for key in sorted(catalogue.keys())]

    print("Guardando JSONL compacto...")
    write_jsonl(records, output_path)

    print("Guardando informe...")
    report = build_report(catalogue, xl_path, annexes_path, output_path, len(xl_records), len(annex_records))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\nHecho.")
    print(f"Catálogo IA: {output_path}")
    print(f"Informe:     {report_path}")
    print(f"Registros:   {report['total_records']}")
    print(f"Con XL:      {report['with_cosing_xl']}")
    print(f"Con regul.:  {report['with_regulatory']}")
    print(f"XL + regul.: {report['xl_and_regulatory']}")
    print(f"Solo XL:     {report['xl_only']}")
    print(f"Solo regul.: {report['regulatory_only']}")


if __name__ == "__main__":
    main()
