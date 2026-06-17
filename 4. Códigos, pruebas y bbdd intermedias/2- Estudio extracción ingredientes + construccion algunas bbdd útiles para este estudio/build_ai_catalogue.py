from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
INPUT_CATALOGUE_PATH = BASE_DIR / "ingredient_catalogue.json"
OUTPUT_AI_CATALOGUE_PATH = BASE_DIR / "ai_ingredient_catalogue.jsonl"
OUTPUT_REPORT_PATH = BASE_DIR / "ai_ingredient_catalogue_report.json"

EMPTY_STRINGS = {"", "none", "null", "nan", "n/a", "na"}


def is_empty(value: Any) -> bool:
    """Devuelve True si un valor no aporta información real."""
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
    """
    Limpia recursivamente campos vacíos, pero conserva toda la información no vacía.

    Elimina:
    - None
    - ""
    - []
    - {}
    - listas/dicts que, tras limpiar, se quedan vacíos
    """
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            # Campos internos del catálogo, usados solo durante la construcción.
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
    return [value]


def unique_flat(values: list[Any]) -> list[Any]:
    out = []
    seen = set()
    for value in values:
        if is_empty(value):
            continue
        marker = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        if marker not in seen:
            seen.add(marker)
            out.append(value)
    return out


def load_catalogue(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(
            f"No encuentro ingredient_catalogue.json en: {path}\n"
            "Ejecuta primero build_catalogue.py o indica la ruta con --catalogue."
        )

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise TypeError("ingredient_catalogue.json debe ser un diccionario JSON.")

    return data


def get_regulatory_class_values(regulatory_records: list[dict[str, Any]]) -> list[str]:
    values: list[str] = []
    for record in regulatory_records:
        metadata = record.get("metadata") or {}
        for key in ("regulation_class", "regulation_class_es"):
            value = metadata.get(key)
            if value:
                values.append(str(value))
        value = record.get("regulation_class")
        if value:
            values.append(str(value))
    return sorted(set(values))


def get_regulatory_annex_values(regulatory_records: list[dict[str, Any]]) -> list[str]:
    values: list[str] = []
    for record in regulatory_records:
        metadata = record.get("metadata") or {}
        annex = metadata.get("annex_number") or record.get("annex")
        if annex:
            values.append(str(annex))
    return sorted(set(values))


def build_evidence_text(record: dict[str, Any], max_chars: int = 1200) -> str:
    """
    Texto auxiliar breve para la IA.

    No sustituye a los datos estructurados. Solo ayuda a Gemini a leer rápido
    lo importante sin tener que inferirlo de muchos campos.
    """
    canonical = record.get("canonical_inci") or "Ingrediente sin nombre"
    parts: list[str] = [str(canonical)]

    derived = record.get("derived") or {}
    sources = record.get("sources") or {}
    cosing_records = ensure_list(sources.get("cosing_xl"))
    regulatory_records = ensure_list(sources.get("regulatory"))

    functions = derived.get("functions") or []
    if functions:
        parts.append("Functions: " + ", ".join(map(str, functions[:12])))

    cas_numbers = derived.get("cas_numbers") or []
    if cas_numbers:
        parts.append("CAS: " + ", ".join(map(str, cas_numbers[:8])))

    ec_numbers = derived.get("ec_numbers") or []
    if ec_numbers:
        parts.append("EC: " + ", ".join(map(str, ec_numbers[:8])))

    annexes = derived.get("annexes") or []
    if annexes:
        parts.append("Annexes: " + ", ".join(map(str, annexes[:8])))

    regulatory_classes = derived.get("regulatory_classes") or []
    if regulatory_classes:
        parts.append("Regulatory class: " + ", ".join(map(str, regulatory_classes[:8])))

    restrictions: list[str] = []
    for cosing in cosing_records:
        for key in ("otherRestrictions", "maxConcentration", "wordingConditions"):
            for value in ensure_list(cosing.get(key)):
                if value:
                    restrictions.append(str(value))

    for regulatory in regulatory_records:
        metadata = regulatory.get("metadata") or {}
        for key in (
            "max_concentration_ready",
            "warnings_text",
            "use_conditions",
            "other_info",
            "global_safety_warnings",
            "global_label_warnings",
        ):
            for value in ensure_list(metadata.get(key)):
                if value:
                    restrictions.append(str(value))

    restrictions = unique_flat(restrictions)
    if restrictions:
        parts.append("Relevant restrictions/warnings: " + " | ".join(restrictions[:5]))

    if not cosing_records and not regulatory_records:
        parts.append("Only found in glossary/catalogue; no CosIng XL or regulatory details available in local data.")

    text = ". ".join(part.strip(" .") for part in parts if part).strip()
    if not text.endswith("."):
        text += "."

    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + "..."

    return text


def build_ai_record(catalogue_key: str, entry: dict[str, Any], *, include_evidence_text: bool, max_evidence_chars: int) -> dict[str, Any]:
    """Convierte una entrada de ingredient_catalogue.json en un registro compacto para IA."""
    canonical = entry.get("canonical_inci") or entry.get("inciName") or catalogue_key
    normalised_name = entry.get("normalised_name") or catalogue_key

    glossary_names = clean_empty(entry.get("glossary_names", []))
    cosing_records = clean_empty(entry.get("cosing_records", []))
    regulatory_records = clean_empty(entry.get("regulatory_records", []))

    sources: dict[str, Any] = {}
    if entry.get("in_glossary") or glossary_names:
        sources["glossary"] = clean_empty({
            "in_glossary": bool(entry.get("in_glossary")),
            "names": glossary_names,
        })
    if cosing_records:
        sources["cosing_xl"] = cosing_records
    if regulatory_records:
        sources["regulatory"] = regulatory_records

    derived = clean_empty({
        "functions": entry.get("functions", []),
        "annexes": unique_flat(ensure_list(entry.get("annexes", [])) + get_regulatory_annex_values(ensure_list(regulatory_records))),
        "cas_numbers": entry.get("cas_numbers", []),
        "ec_numbers": entry.get("ec_numbers", []),
        "classifications": entry.get("classifications", []),
        "regulatory_classes": get_regulatory_class_values(ensure_list(regulatory_records)),
    })

    known_keys = {
        "canonical_inci",
        "normalised_name",
        "glossary_names",
        "in_glossary",
        "has_cosing",
        "has_regulatory",
        "cosing_records",
        "regulatory_records",
        "functions",
        "annexes",
        "cas_numbers",
        "ec_numbers",
        "classifications",
    }
    extra = clean_empty({key: value for key, value in entry.items() if key not in known_keys and not str(key).startswith("_")})

    record = clean_empty({
        "catalogue_key": catalogue_key,
        "canonical_inci": canonical,
        "normalised_name": normalised_name,
        "source_presence": {
            "in_glossary": bool(entry.get("in_glossary")),
            "has_cosing": bool(cosing_records),
            "has_regulatory": bool(regulatory_records),
        },
        "sources": sources,
        "derived": derived,
        "catalogue_extra": extra,
    })

    if include_evidence_text:
        record["evidence_text"] = build_evidence_text(record, max_chars=max_evidence_chars)

    return clean_empty(record)


def write_jsonl(records: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def build_report(records: list[dict[str, Any]], input_path: Path, output_path: Path) -> dict[str, Any]:
    total = len(records)
    with_glossary = sum(1 for r in records if (r.get("source_presence") or {}).get("in_glossary"))
    with_cosing = sum(1 for r in records if (r.get("source_presence") or {}).get("has_cosing"))
    with_regulatory = sum(1 for r in records if (r.get("source_presence") or {}).get("has_regulatory"))
    glossary_only = sum(
        1
        for r in records
        if (r.get("source_presence") or {}).get("in_glossary")
        and not (r.get("source_presence") or {}).get("has_cosing")
        and not (r.get("source_presence") or {}).get("has_regulatory")
    )
    return {
        "input_catalogue": str(input_path),
        "output_ai_catalogue": str(output_path),
        "total_records": total,
        "with_glossary": with_glossary,
        "with_cosing_xl": with_cosing,
        "with_regulatory": with_regulatory,
        "glossary_only": glossary_only,
        "xl_only": sum(
            1
            for r in records
            if not (r.get("source_presence") or {}).get("in_glossary")
            and (r.get("source_presence") or {}).get("has_cosing")
        ),
        "regulatory_only": sum(
            1
            for r in records
            if not (r.get("source_presence") or {}).get("in_glossary")
            and not (r.get("source_presence") or {}).get("has_cosing")
            and (r.get("source_presence") or {}).get("has_regulatory")
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Genera ai_ingredient_catalogue.jsonl: catálogo compacto para IA, un ingrediente por línea."
    )
    parser.add_argument("--catalogue", default=str(INPUT_CATALOGUE_PATH), help="Ruta a ingredient_catalogue.json")
    parser.add_argument("--output", default=str(OUTPUT_AI_CATALOGUE_PATH), help="Salida JSONL compacta")
    parser.add_argument("--report", default=str(OUTPUT_REPORT_PATH), help="Informe JSON de construcción")
    parser.add_argument("--skip-glossary-only", action="store_true", help="No exporta ingredientes que solo estén en glosario")
    parser.add_argument("--no-evidence-text", action="store_true", help="No añade evidence_text auxiliar")
    parser.add_argument("--max-evidence-chars", type=int, default=1200, help="Longitud máxima de evidence_text")
    args = parser.parse_args()

    input_path = Path(args.catalogue)
    output_path = Path(args.output)
    report_path = Path(args.report)

    print("Cargando ingredient_catalogue.json...")
    catalogue = load_catalogue(input_path)

    print("Construyendo catálogo compacto para IA...")
    records: list[dict[str, Any]] = []
    for key in sorted(catalogue.keys()):
        entry = catalogue[key]
        record = build_ai_record(
            key,
            entry,
            include_evidence_text=not args.no_evidence_text,
            max_evidence_chars=args.max_evidence_chars,
        )

        source_presence = record.get("source_presence") or {}
        if args.skip_glossary_only:
            if source_presence.get("in_glossary") and not source_presence.get("has_cosing") and not source_presence.get("has_regulatory"):
                continue

        records.append(record)

    print("Guardando JSONL compacto...")
    write_jsonl(records, output_path)

    print("Guardando informe...")
    report = build_report(records, input_path, output_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\nHecho.")
    print(f"Catálogo IA: {output_path}")
    print(f"Informe:     {report_path}")
    print(f"Registros:   {report['total_records']}")
    print(f"Con XL:      {report['with_cosing_xl']}")
    print(f"Con regul.:  {report['with_regulatory']}")
    print(f"Solo glos.:  {report['glossary_only']}")


if __name__ == "__main__":
    main()
