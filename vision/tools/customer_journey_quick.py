"""Compile the maintained quick XLSX into the ordinary journey ledger schema."""
from __future__ import annotations

import json
from pathlib import Path
import re

try:
    from customer_journey_workbook import identifiers, sha256, table, workbook_cells
except ModuleNotFoundError:
    from tools.customer_journey_workbook import identifiers, sha256, table, workbook_cells


REPO = Path(__file__).resolve().parents[1]
QUICK_BOOK = REPO / 'test/customer-journey/AnetVision-Core-Feature-Customer-Journey-Test-Cases.xlsx'
FULL_JSON = REPO / 'test/customer-journey/suite.json'
CASE_HEADERS = ['ID', 'Module', 'Core journey', 'Sampling and preconditions', 'Resource IDs',
                'Estimate min\nminutes', 'Estimate max\nminutes', 'Cleanup and dependencies',
                'Full-suite source\npartial coverage only', 'Execution status', 'Failure reason / evidence', 'Review comments']
STEP_HEADERS = ['Case ID', 'Step ID', 'Action', 'Verifiable expectation', 'Minimum evidence',
                'Actual result', 'Step status', 'Failure reason / next step', 'Evidence path']
MODEL_RESOURCES = {
    'VLM-MODEL': {'title': 'Vision-language model runtime resources', 'kind': 'hardware',
                  'request': 'A VLM model package and tokenizer that run on the target chip, plus the device load result; a raw bmodel is not an importable model.',
                  'owner': 'Test executor / model provider'},
    'DINO-MODEL': {'title': 'Vision detection model runtime resources', 'kind': 'hardware',
                   'request': 'A DINO model package and vocabulary that run on the target chip, plus the device load result.',
                   'owner': 'Test executor / model provider'},
}


def compile_quick(path=QUICK_BOOK):
    path = Path(path)
    original_hash = sha256(path)
    book = workbook_cells(path)
    subtitle = book.get('Overview', {}).get(3, {}).get(1, {}).get('value', '')
    match = re.search(r'\bv(\d+)\.(\d+)\b', subtitle)
    if not match:
        raise ValueError('Overview!A3: quick casebook version vMAJOR.MINOR required')
    version = f'{match.group(1)}.{match.group(2)}.0'
    source = json.loads(FULL_JSON.read_text(encoding='utf-8'))
    source_ids = {case['id'] for case in source['cases']}
    all_resources = dict(source['resourceDefinitions'], **MODEL_RESOURCES)
    cases = []
    lookup = {}
    modules = {}
    for number, row in table(book, 'Core Cases', CASE_HEADERS):
        cid, module, title, pre, resource_text, low, high, cleanup, refs, status, actual, review = row
        if not re.fullmatch(r'Q\d{2}', cid) or cid in lookup:
            raise ValueError(f'Core Cases!A{number}: invalid or duplicate quick case ID')
        if status != 'Not executed' or actual:
            raise ValueError(f'Core Cases!J{number}: result workbook cannot be used as the casebook')
        required = identifiers(resource_text)
        source_refs = identifiers(refs)
        if not title or not module or not pre or not cleanup or not required or not source_refs:
            raise ValueError(f'Core Cases!row {number}: missing case design fields')
        if set(required) - set(all_resources):
            raise ValueError(f'Core Cases!E{number}: unknown resource ID')
        if set(source_refs) - source_ids:
            raise ValueError(f'Core Cases!I{number}: unknown full-suite case ID')
        try:
            estimates = [int(low), int(high)]
        except (ValueError, TypeError):
            raise ValueError(f'Core Cases!F{number}: invalid duration') from None
        if estimates[0] < 1 or estimates[1] < estimates[0]:
            raise ValueError(f'Core Cases!F{number}: invalid duration range')
        case = {'id': cid, 'revision': 1, 'title': title, 'module': module, 'priority': 'P1',
                'journey': 'Core feature quick test', 'preconditions': pre, 'requires': required,
                'resourceNotes': resource_text, 'steps': [], 'assertions': [], 'expected': '',
                'cleanup': cleanup, 'method': 'Codex step-by-step operation and evidence recording',
                'executor': 'codex-ui-and-evidence', 'applicability': 'The current deployment has the matching feature',
                'source': 'Full-suite cases: ' + ', '.join(source_refs), 'sourceCaseIds': source_refs,
                'suite': 'Core feature quick test', 'review': review, 'evidenceRequirements': '',
                'estimatedMinutes': estimates}
        cases.append(case)
        lookup[cid] = case
        modules.setdefault(module, {'code': module, 'name': module, 'journey': 'Core feature quick test',
                                    'route': 'Core Cases', 'source': 'Full-suite mapping'})
    for number, row in table(book, 'Steps and Checks', STEP_HEADERS):
        cid, step_id, action, expected, evidence, actual, status, reason, path_text = row
        if cid not in lookup or not re.fullmatch(re.escape(cid) + r'-S\d{2}', step_id):
            raise ValueError(f'Steps and Checks!A{number}: unknown case or invalid step ID')
        if status != 'Not executed' or actual or reason or path_text:
            raise ValueError(f'Steps and Checks!G{number}: result workbook cannot be used as the casebook')
        if not action or not expected or not evidence:
            raise ValueError(f'Steps and Checks!row {number}: action, expected and evidence required')
        case = lookup[cid]
        next_number = len(case['steps']) + 1
        if step_id != f'{cid}-S{next_number:02}':
            raise ValueError(f'Steps and Checks!B{number}: steps must be sequential within each case')
        case['steps'].append({'id': step_id, 'text': action})
        case['assertions'].append({'id': f'{cid}-A{next_number:02}', 'text': expected})
        case['evidenceRequirements'] += (('\n' if case['evidenceRequirements'] else '') +
                                         step_id + ': ' + evidence)
        case['expected'] += (('\n' if case['expected'] else '') + expected)
    if any(not c['steps'] for c in cases):
        raise ValueError('Every quick case needs at least one step and assertion')
    if sha256(path) != original_hash:
        raise ValueError('Quick workbook changed during compilation')
    used = {r for case in cases for r in case['requires']}
    return {'schemaVersion': 1, 'suiteKind': 'quick', 'version': version,
            'title': 'AnetVision core feature customer journey cases',
            'generatedFrom': {'workbook': path.name, 'sha256': original_hash,
                              'doNotEdit': 'Generated from the quick XLSX; edit the maintained workbook instead.'},
            'resourceDefinitions': {rid: all_resources[rid] for rid in sorted(used)},
            'modules': list(modules.values()), 'cases': cases}
