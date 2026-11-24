"""Read the maintained XLSX into the execution schema (Python standard library).

Authoring/export uses the Codex bundled Artifact Tool; this reader never runs
cell formulas, macros or external links. Sheet/row/cell errors are actionable.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import posixpath
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile

NS = {'x': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
REL = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'
CASE_HEADERS = ['Case ID', 'Journey', 'Module', 'Priority', 'Test item', 'Preconditions', 'Resources',
                'Steps', 'Expected result', 'Cleanup and restore', 'Evidence required', 'Execution method', 'Regression tier',
                'Applicability', 'Source', 'Execution status', 'Review comments', 'Actual result / evidence links', 'Defect ID',
                'Revision', 'Resource IDs', 'Executor', 'Failure reason', 'Failed steps', 'Evidence links',
                'Tested version', 'Executed at', 'Cleanup result', 'Record source']
RESOURCE_HEADERS = ['Resource IDs', 'Resource name', 'Type', 'Preparation', 'Provider', 'Required fields', 'Notes']
EXTRA_HEADERS = ['Case ID', 'Check ID', 'Check']
MATRIX_HEADERS = {
    'Device Matrix': ['Instance ID', 'Device', 'Protocol', 'Channel or stream', 'Combination and preconditions', 'Linked cases', 'Done when', 'Execution status', 'Description'],
    'Parameter Coverage': ['Parameter record ID', 'Owner type', 'Owner ID', 'Owner name', 'Parameter key', 'Parameter name', 'Resource platform', 'Default', 'Constraint or enum', 'Depends on', 'Meaning', 'Input and behaviour tests', 'Linked cases', 'Execution status', 'Review comments'],
    'Component Coverage': ['Component directory', 'Component ID', 'Component name', 'Resource platform', 'Linked cases', 'Component description', 'Item-by-item checks', 'Source reference', 'Execution status', 'Review comments'],
    'API Coverage': ['API record ID', 'API path', 'Auth declaration', 'Business module', 'Business cases', 'Common contract cases', 'Operation type', 'Registered in', 'Execution status', 'Review comments'],
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def column_number(ref):
    result = 0
    for c in re.match(r'[A-Z]+', ref).group():
        result = result * 26 + ord(c) - 64
    return result


def workbook_cells(path):
    """Return sparse sheet rows, preserving string IDs and rejecting formulas later."""
    with zipfile.ZipFile(path) as z:
        if len(z.infolist()) > 10000 or sum(i.file_size for i in z.infolist()) > 100_000_000:
            raise ValueError('Workbook exceeds the supported test-catalog size')
        for info in z.infolist():
            if info.filename.endswith('.xml'):
                raw = z.read(info.filename)
                if b'<!DOCTYPE' in raw or b'<!ENTITY' in raw:
                    raise ValueError('XML entity declarations are not supported')
        strings = []
        if 'xl/sharedStrings.xml' in z.namelist():
            strings = [''.join(t.text or '' for t in si.findall('.//x:t', NS))
                       for si in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('x:si', NS)]
        relationships = {r.attrib['Id']: r.attrib for r in ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))}
        wb = ET.fromstring(z.read('xl/workbook.xml'))
        output = {}
        for sheet in wb.findall('x:sheets/x:sheet', NS):
            rel = relationships[sheet.attrib[REL]]
            if rel.get('TargetMode') == 'External':
                raise ValueError('External sheets are not supported')
            target = rel['Target']
            filename = target.lstrip('/') if target.startswith('/') else posixpath.normpath('xl/' + target)
            if not filename.startswith('xl/'):
                raise ValueError('Invalid sheet relationship')
            rows = {}
            tree = ET.fromstring(z.read(filename))
            for row in tree.findall('x:sheetData/x:row', NS):
                cells = {}
                for cell in row.findall('x:c', NS):
                    ref = cell.attrib['r']
                    value = cell.find('x:v', NS)
                    value = value.text if value is not None else ''
                    kind = cell.get('t')
                    if kind == 's': value = strings[int(value)]
                    elif kind == 'inlineStr': value = ''.join(t.text or '' for t in cell.findall('.//x:t', NS))
                    cells[column_number(ref)] = {'value': value or '', 'formula': cell.find('x:f', NS) is not None, 'ref': ref}
                rows[int(row.attrib['r'])] = cells
            output[sheet.attrib['name']] = rows
        return output


def table(book, sheet, headers, required=True):
    if sheet not in book:
        if required: raise ValueError('Missing sheet: ' + sheet)
        return []
    rows = book[sheet]
    actual = [rows.get(4, {}).get(i + 1, {}).get('value', '') for i in range(len(headers))]
    if actual != headers:
        raise ValueError(f'{sheet}!row 4: expected headers {headers}, found {actual}')
    output = []
    for number, cells in sorted(rows.items()):
        if number <= 4: continue
        values = []
        for i in range(len(headers)):
            c = cells.get(i + 1, {})
            if c.get('formula'):
                raise ValueError(f'{sheet}!{c["ref"]}: catalog fields must be literal values, not formulas')
            values.append(c.get('value', ''))
        if not any(str(v).strip() for v in values): continue
        if not values[0]: raise ValueError(f'{sheet}!A{number}: missing record ID')
        output.append((number, values))
    return output


def identifiers(value):
    return [s.strip() for s in re.split(r'[;,\n]+', str(value)) if s.strip()]


def compile_workbook(path):
    source_hash = sha256(path)
    book = workbook_cells(path)
    overview = book.get('Overview', {})
    settings = {cells.get(1, {}).get('value'): cells.get(2, {}).get('value', '') for cells in overview.values()}
    for row in overview.values():
        if row.get(1, {}).get('value') in ('Casebook version', 'Workbook format', 'Document type') and row.get(2, {}).get('formula'):
            raise ValueError('Workbook settings cannot be formulas')
    if settings.get('Workbook format') != 'anetvision-casebook-v1':
        raise ValueError('Unsupported workbook format; use the maintained casebook, not the v0.1 draft')
    if settings.get('Document type') != 'Casebook':
        raise ValueError('Result workbooks cannot be used as the maintained casebook')
    version = settings.get('Casebook version')
    if not version or not re.fullmatch(r'\d+\.\d+\.\d+', version):
        raise ValueError('Overview: Casebook version must be semantic version, e.g. 1.1.0')
    resources = {}
    for n, row in table(book, 'Resources and Gaps', RESOURCE_HEADERS):
        rid, title, kind, request, owner, fields, note = row
        if rid in resources: raise ValueError(f'Resources and Gaps!A{n}: duplicate resource ID {rid}')
        if not title or not kind or not request: raise ValueError(f'Resources and Gaps!row {n}: missing resource definition')
        resource = dict(title=title, kind=kind, request=request, owner=owner)
        if fields: resource['fields'] = identifiers(fields)
        if note: resource['note'] = note
        resources[rid] = resource
    cases = []
    modules = {}
    for n, row in table(book, 'Test Cases', CASE_HEADERS):
        d = dict(zip(CASE_HEADERS, row)); cid = d['Case ID']
        if not re.fullmatch(r'[A-Z]+-\d+', cid): raise ValueError(f'Test Cases!A{n}: invalid case ID {cid}')
        revision = str(d['Revision'])
        if not re.fullmatch(r'[1-9]\d*', revision): raise ValueError(f'Test Cases!T{n}: Revision must be a positive integer')
        actions = [re.sub(r'^\d+\.\s*', '', s).strip() for s in d['Steps'].splitlines() if s.strip()]
        c = dict(id=cid, revision=int(revision), title=d['Test item'], module=d['Module'], priority=d['Priority'], journey=d['Journey'],
                 preconditions=d['Preconditions'], requires=identifiers(d['Resource IDs']), resourceNotes=d['Resources'],
                 steps=[{'id': f'{cid}.S{i + 1:02}', 'text': text} for i, text in enumerate(actions)],
                 assertions=[{'id': cid + '.A01', 'text': d['Expected result']}], expected=d['Expected result'], cleanup=d['Cleanup and restore'],
                 method=d['Execution method'], executor=d['Executor'], applicability=d['Applicability'], source=d['Source'], suite=d['Regression tier'],
                 review=d['Review comments'], evidenceRequirements=d['Evidence required'])
        if c['priority'] not in ('P0', 'P1', 'P2'): raise ValueError(f'Test Cases!D{n}: priority must be P0/P1/P2')
        cases.append(c)
        code = cid.split('-')[0]
        modules.setdefault(code, {'code': code, 'name': c['module'], 'journey': c['journey'], 'route': 'See Feature Coverage', 'source': c['source']})
    lookup = {c['id']: c for c in cases}
    if len(lookup) != len(cases): raise ValueError('Test Cases: duplicate case ID')
    def attach(ids, aid, text, location):
        owners = identifiers(ids)
        if not owners: raise ValueError(f'{location}: missing case reference')
        for cid in owners:
            if cid not in lookup: raise ValueError(f'{location}: unknown case reference {cid}')
            lookup[cid]['assertions'].append({'id': cid + '.' + aid, 'text': text})
    for n, r in table(book, 'Device Matrix', MATRIX_HEADERS['Device Matrix']):
        attach(r[5], r[0], f'{r[1]} / {r[2]} / {r[3]}: {r[4]}; {r[6]}. {r[8]}', f'Device Matrix!row {n}')
    for n, r in table(book, 'Parameter Coverage', MATRIX_HEADERS['Parameter Coverage']):
        attach(r[12], r[0], f'Parameter {r[3]} / {r[4]} ({r[5]}): {r[11]}. Default: {r[7]}; constraint: {r[8]}; depends on: {r[9]}; meaning: {r[10]}; platform: {r[6]}.', f'Parameter Coverage!row {n}')
    for n, r in table(book, 'Component Coverage', MATRIX_HEADERS['Component Coverage']):
        attach(r[4], 'COMP-' + r[0] + '-' + r[1], f'{r[0]}/{r[1]} {r[2]}: {r[5]}; {r[6]}; platform: {r[3]}.', f'Component Coverage!row {n}')
    for n, r in table(book, 'API Coverage', MATRIX_HEADERS['API Coverage']):
        attach('API-001', r[0], f'{r[1]}: anonymous / logged-in / expired-credential boundaries; auth declaration: {r[2]}. Write operations run only on objects created in this round.', f'API Coverage!row {n}')
        attach('API-002', r[0], f'{r[1]}: prepare separate valid / missing-parameter / wrong-type requests per the current contract and check fields and errors; {r[6]}.', f'API Coverage!row {n}')
    for n, r in table(book, 'Extra Checks', EXTRA_HEADERS):
        if not re.fullmatch(r'[A-Za-z0-9_-]+', r[1]) or not r[2]: raise ValueError(f'Extra Checks!row {n}: invalid check ID/text')
        attach(r[0], 'EXTRA-' + r[1], r[2], f'Extra Checks!row {n}')
    if sha256(path) != source_hash:
        raise ValueError('Workbook changed during compilation; save it and retry')
    return dict(schemaVersion=1, version=version, title='AnetVision full customer journey casebook',
                generatedFrom={'workbook': Path(path).name, 'sha256': source_hash, 'doNotEdit': 'Generated from the XLSX; edit the maintained workbook instead.'},
                resourceDefinitions=resources, modules=list(modules.values()), cases=cases)


def artifact_runtime():
    """Resolve the Codex runtime without installing or using repository dependencies."""
    base = Path.home() / '.cache/codex-runtimes/codex-primary-runtime/dependencies'
    node = Path(os.environ.get('ANET_VISION_JOURNEY_NODE', str(base / 'node/bin' / ('node.exe' if os.name == 'nt' else 'node'))))
    modules = Path(os.environ.get('ANET_VISION_JOURNEY_NODE_MODULES', str(base / 'node/node_modules')))
    if not node.is_file() or not (modules / '@oai/artifact-tool/package.json').is_file():
        raise ValueError('XLSX export needs the Codex bundled Node and @oai/artifact-tool. Locate with load_workspace_dependencies, then set ANET_VISION_JOURNEY_NODE and ANET_VISION_JOURNEY_NODE_MODULES. HTML/JSON results remain saved.')
    return node, modules


def export_results(run, suite, meta):
    run = Path(run)
    if not meta.get('workbookSnapshot'):
        raise ValueError('This legacy run has no frozen XLSX. Create a new XLSX-backed run and import legacy records explicitly.')
    node, modules = artifact_runtime()
    script_name = 'customer_journey_quick_xlsx.mjs' if suite.get('suiteKind') == 'quick' else 'customer_journey_xlsx.mjs'
    script = Path(__file__).with_name(script_name)
    result = subprocess.run([str(node), str(script), str(run), str(modules)], text=True,
                            encoding='utf-8', errors='replace', capture_output=True, timeout=180)
    if result.returncode:
        raise ValueError('XLSX export failed; HTML/JSON remain saved. ' + result.stderr[-1500:])
    return json.loads(result.stdout.strip().splitlines()[-1])
