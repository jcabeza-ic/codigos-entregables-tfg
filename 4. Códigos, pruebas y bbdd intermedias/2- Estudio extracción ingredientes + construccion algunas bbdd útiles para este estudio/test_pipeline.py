from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Este archivo está pensado para vivir en la misma carpeta que:
# - ingredient_engine.py
# - ingredient_catalogue.json
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CATALOGUE_PATH = BASE_DIR / 'ingredient_catalogue.json'
DEFAULT_REPORT_PATH = BASE_DIR / 'pipeline_test_results.json'

# Permitimos importar ingredient_engine.py desde la propia carpeta del script.
sys.path.insert(0, str(BASE_DIR))

try:
    from ingredient_engine import load_catalogue, resolve_ocr_text
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        'No he podido importar ingredient_engine.py.\n'
        'Asegúrate de que test_pipeline.py está en la misma carpeta que ingredient_engine.py.'
    ) from exc


SAMPLE_CASES: list[dict[str, Any]] = [
    {
        'name': 'Caso limpio básico',
        'text': 'Ingredients: Aqua, Glycerin, Niacinamide, Sodium Hyaluronate, Parfum',
        'expected': ['AQUA', 'GLYCERIN', 'NIACINAMIDE', 'SODIUM HYALURONATE', 'PARFUM'],
    },
    {
        'name': 'Caso con errores OCR típicos',
        'text': (
            'Ingredients: Aqua/Water/Eau, Giycerin, Niacinamlde, '
            '1,2-Hexanediol, SODlUM HYALURONATE, T0COPHEROL, Parfum'
        ),
        'expected': [
            'AQUA',
            'GLYCERIN',
            'NIACINAMIDE',
            '1,2-HEXANEDIOL',
            'SODIUM HYALURONATE',
            'TOCOPHEROL',
            'PARFUM',
        ],
    },
    {
        'name': 'Caso con coma numérica y punto y coma',
        'text': 'INCI: Aqua, 1,2-Hexanediol, Caprylyl Glycol; Phenoxyethanol, Sodium Benzoate',
        'expected': ['AQUA', '1,2-HEXANEDIOL', 'CAPRYLYL GLYCOL', 'PHENOXYETHANOL', 'SODIUM BENZOATE'],
    },
    {
        'name': 'Caso con alias habituales de etiqueta',
        'text': 'Water, Fragrance, Tocopherol',
        'expected': ['AQUA', 'PARFUM', 'TOCOPHEROL'],
    },
    {
        'name': 'Caso con colorantes CI',
        'text': 'Ingredients: CI 77491, CI 77492, CI 77499',
        'expected': ['CI 77491', 'CI 77492', 'CI 77499'],
    },
    {
        'name': 'Caso etiqueta realista sencilla',
        'text': (
            'Aqua, Coco-Caprylate/Caprate, Butyrospermum Parkii Butter, '
            'Aloe Barbadensis Leaf Juice, Xanthan Gum, Citric Acid'
        ),
        'expected': [
            'AQUA',
            'COCO-CAPRYLATE/CAPRATE',
            'BUTYROSPERMUM PARKII BUTTER',
            'ALOE BARBADENSIS LEAF JUICE',
            'XANTHAN GUM',
            'CITRIC ACID',
        ],
    },
]


def normalise_for_check(value: Any) -> str:
    """Normalización mínima solo para comparar esperados frente a resultados."""
    if value is None:
        return ''
    return str(value).strip().upper()


def compact_item(item: dict[str, Any]) -> dict[str, Any]:
    """Reduce cada resultado a lo necesario para revisar la prueba."""
    suggestions = []
    for suggestion in item.get('suggestions', [])[:3]:
        suggestions.append({
            'canonical_inci': suggestion.get('canonical_inci'),
            'score': suggestion.get('score'),
        })

    return {
        'raw': item.get('raw'),
        'canonical_inci': item.get('canonical_inci'),
        'confidence': item.get('confidence'),
        'match_type': item.get('match_type'),
        'needs_review': item.get('needs_review'),
        'suggestions': suggestions,
    }


def check_expected(result: dict[str, Any], expected: list[str]) -> dict[str, Any]:
    """Comprueba si los ingredientes canónicos coinciden con lo esperado."""
    actual = [item.get('canonical_inci') for item in result.get('resolved_ingredients', [])]

    actual_norm = [normalise_for_check(item) for item in actual]
    expected_norm = [normalise_for_check(item) for item in expected]

    ok = actual_norm == expected_norm

    differences = []
    max_len = max(len(actual_norm), len(expected_norm))
    for index in range(max_len):
        actual_value = actual[index] if index < len(actual) else None
        expected_value = expected[index] if index < len(expected) else None
        if normalise_for_check(actual_value) != normalise_for_check(expected_value):
            differences.append({
                'position': index + 1,
                'expected': expected_value,
                'actual': actual_value,
            })

    return {
        'ok': ok,
        'expected': expected,
        'actual': actual,
        'differences': differences,
    }


def run_case(
    case: dict[str, Any],
    catalogue: dict[str, dict[str, Any]],
    *,
    include_context: bool = False,
) -> dict[str, Any]:
    result = resolve_ocr_text(case['text'], catalogue, include_context=include_context)
    expected = case.get('expected') or []
    expected_check = check_expected(result, expected) if expected else None

    unresolved = [
        compact_item(item)
        for item in result.get('resolved_ingredients', [])
        if not item.get('canonical_inci')
    ]
    needs_review = [
        compact_item(item)
        for item in result.get('resolved_ingredients', [])
        if item.get('needs_review')
    ]

    return {
        'name': case['name'],
        'text': case['text'],
        'parsed_ingredients': result.get('parsed_ingredients', []),
        'resolved_ingredients': [compact_item(item) for item in result.get('resolved_ingredients', [])],
        'summary': {
            'total_parsed': result.get('total_parsed', 0),
            'total_resolved': result.get('total_resolved', 0),
            'total_needs_review': result.get('total_needs_review', 0),
            'total_unresolved': len(unresolved),
        },
        'expected_check': expected_check,
        'unresolved': unresolved,
        'needs_review': needs_review,
    }


def print_case_report(case_report: dict[str, Any]) -> None:
    print('\n' + '=' * 90)
    print(case_report['name'])
    print('=' * 90)
    print('Texto:')
    print(case_report['text'])

    print('\nIngredientes detectados:')
    for item in case_report['parsed_ingredients']:
        print(f'  - {item}')

    print('\nResolución:')
    for item in case_report['resolved_ingredients']:
        status = 'REVISAR' if item.get('needs_review') else 'OK'
        canonical = item.get('canonical_inci') or 'NO RESUELTO'
        print(
            f"  [{status}] {item.get('raw')}  ->  {canonical}  "
            f"({item.get('match_type')}, {item.get('confidence')})"
        )

        if item.get('needs_review') and item.get('suggestions'):
            suggestions = ', '.join(
                f"{s.get('canonical_inci')} ({s.get('score')})"
                for s in item['suggestions']
            )
            print(f'       Sugerencias: {suggestions}')

    summary = case_report['summary']
    print('\nResumen:')
    print(
        f"  Parseados: {summary['total_parsed']} | "
        f"Resueltos: {summary['total_resolved']} | "
        f"Revisión: {summary['total_needs_review']} | "
        f"No resueltos: {summary['total_unresolved']}"
    )

    expected_check = case_report.get('expected_check')
    if expected_check:
        print('\nComprobación esperada:')
        if expected_check['ok']:
            print('  OK: coincide con lo esperado.')
        else:
            print('  ERROR: no coincide con lo esperado.')
            for difference in expected_check['differences']:
                print(
                    f"  Posición {difference['position']}: "
                    f"esperado={difference['expected']} | actual={difference['actual']}"
                )


def build_global_summary(case_reports: list[dict[str, Any]]) -> dict[str, Any]:
    total_cases = len(case_reports)
    cases_with_unresolved = sum(1 for case in case_reports if case['summary']['total_unresolved'] > 0)
    cases_with_review = sum(1 for case in case_reports if case['summary']['total_needs_review'] > 0)

    expected_checks = [case.get('expected_check') for case in case_reports if case.get('expected_check')]
    expected_ok = sum(1 for check in expected_checks if check and check.get('ok'))

    return {
        'total_cases': total_cases,
        'cases_with_unresolved': cases_with_unresolved,
        'cases_with_review': cases_with_review,
        'expected_checks_total': len(expected_checks),
        'expected_checks_ok': expected_ok,
        'expected_checks_failed': len(expected_checks) - expected_ok,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='Prueba final del pipeline de recuperación de nombres INCI.')
    parser.add_argument('--catalogue', default=str(DEFAULT_CATALOGUE_PATH), help='Ruta a ingredient_catalogue.json')
    parser.add_argument('--text', default=None, help='Texto personalizado para probar una única etiqueta')
    parser.add_argument('--with-context', action='store_true', help='Incluye contexto compacto de CosIng/regulatory')
    parser.add_argument('--save', default=str(DEFAULT_REPORT_PATH), help='Ruta donde guardar el informe JSON')
    parser.add_argument('--strict', action='store_true', help='Devuelve código de error si hay fallos esperados o no resueltos')
    args = parser.parse_args()

    catalogue_path = Path(args.catalogue)
    print(f'Cargando catálogo: {catalogue_path}')
    catalogue = load_catalogue(catalogue_path)

    if args.text:
        cases = [{
            'name': 'Texto personalizado',
            'text': args.text,
            'expected': [],
        }]
    else:
        cases = SAMPLE_CASES

    case_reports = [
        run_case(case, catalogue, include_context=args.with_context)
        for case in cases
    ]

    for case_report in case_reports:
        print_case_report(case_report)

    global_summary = build_global_summary(case_reports)

    final_report = {
        'catalogue_path': str(catalogue_path),
        'include_context': bool(args.with_context),
        'summary': global_summary,
        'cases': case_reports,
    }

    save_path = Path(args.save)
    with save_path.open('w', encoding='utf-8') as f:
        json.dump(final_report, f, ensure_ascii=False, indent=2)

    print('\n' + '#' * 90)
    print('RESUMEN GLOBAL')
    print('#' * 90)
    print(json.dumps(global_summary, ensure_ascii=False, indent=2))
    print(f'\nInforme guardado en: {save_path}')

    if args.strict:
        has_failed_expected = global_summary['expected_checks_failed'] > 0
        has_unresolved = global_summary['cases_with_unresolved'] > 0
        if has_failed_expected or has_unresolved:
            raise SystemExit(1)


if __name__ == '__main__':
    main()
