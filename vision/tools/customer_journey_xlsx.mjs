// Result export only. The maintained workbook is never overwritten.
import fs from 'node:fs/promises';
import path from 'node:path';
import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';

const [runArg, modules] = process.argv.slice(2);
if (!runArg || !modules) throw new Error('Usage: customer_journey_xlsx.mjs <run> <bundled-node-modules>');
const run = path.resolve(runArg);
const requireBundled = createRequire(path.join(path.resolve(modules), '_journey_loader.cjs'));
const { FileBlob, SpreadsheetFile } = await import(pathToFileURL(requireBundled.resolve('@oai/artifact-tool')).href);
const read = async name => JSON.parse(await fs.readFile(path.join(run, name), 'utf8'));
const meta = await read('run.json'), suite = await read('suite.snapshot.json'), results = await read('results.json');
if (!meta.workbookSnapshot || path.basename(meta.workbookSnapshot) !== meta.workbookSnapshot) throw new Error('A frozen XLSX snapshot is required');
const wb = await SpreadsheetFile.importXlsx(await FileBlob.load(path.join(run, meta.workbookSnapshot)));
const labels = { PASS: 'Pass', FAIL: 'Fail', BLOCKED: 'Blocked', PARTIAL: 'Partial', NOT_EXECUTED: 'Not executed', NOT_APPLICABLE: 'Not applicable' };
const literal = x => typeof x === 'string' && x.startsWith('=') ? "'" + x : x;
const col = n => { let s = ''; for (; n; n = Math.floor((n - 1) / 26)) s = String.fromCharCode(65 + (n - 1) % 26) + s; return s; };
const sheet = wb.worksheets.getItem('Test Cases');
const used = sheet.getUsedRange();
const values = sheet.getRange(`A1:AC${used.rowIndex + used.values.length}`).values;
const rows = new Map();
for (let i = 4; i < values.length; i++) {
  const id = values[i][0];
  if (!id) continue;
  if (rows.has(id)) throw new Error(`Duplicate workbook case ID: ${id}`);
  rows.set(id, i + 1);
}
const ids = suite.cases.map(c => c.id);
if (rows.size !== ids.length || Object.keys(results).length !== ids.length || ids.some(id => !rows.has(id) || !results[id])) throw new Error('Workbook/snapshot/result case IDs differ');
const counts = Object.fromEntries(Object.keys(labels).map(k => [k, 0]));
const detailRows = [], historyRows = [], analysisRows = [];
for (const c of suite.cases) {
  const r = results[c.id], row = rows.get(c.id), legacy = r.provenance === 'legacy-case-summary';
  if (!labels[r.status]) throw new Error('Invalid result status: ' + c.id);
  counts[r.status]++;
  const failed = [...(r.steps || []), ...(r.assertions || [])].filter(x => x.status === 'FAIL').map(x => x.id).join('\n');
  const provenance = legacy ? 'Migrated from historical summary; not retested against this XLSX version; no per-step record' : (r.provenance || 'No measured record yet');
  sheet.getRange(`P${row}`).values = [[labels[r.status]]];
  sheet.getRange(`R${row}`).values = [[literal(r.actual || '')]];
  sheet.getRange(`S${row}`).values = [[literal(r.defectId || '')]];
  const at = !legacy && r.at ? new Date(r.at) : null;
  const cleanup = r.cleanup ? `${r.cleanup.status || ''} ${r.cleanup.note || ''}` : 'Not recorded separately';
  const analysis = r.analysis;
  const reason = analysis?.cause || r.reason || '';
  sheet.getRange(`W${row}:AC${row}`).values = [[reason, failed || (legacy && r.status === 'FAIL' ? 'Old record did not mark the step; see actual result' : ''), (r.evidence || []).join('\n'), r.deviceVersion || meta.deviceVersion, at, cleanup, provenance].map(literal)];
  if (!['PASS', 'NOT_APPLICABLE'].includes(r.status)) analysisRows.push([c.id, c.title, labels[r.status], analysis?.category || 'Not analysed yet', reason, analysis?.remaining || 'To be checked item by item', analysis?.nextAction || 'Complete the cause analysis', analysis?.owner || 'Codex', analysis?.certainty || 'UNKNOWN', analysis?.conditions || '', analysis?.caseDesign || '', (analysis?.evidence || []).join('\n')]);
  const oldHeight = sheet.getRange(`A${row}:AC${row}`).format.rowHeight;
  const lines = Math.max(String(r.actual || '').length / 24, String(reason).length / 29, (r.evidence || []).length * 2, failed.split('\n').length);
  sheet.getRange(`A${row}:AC${row}`).format.rowHeight = Math.min(390, Math.max(Number(oldHeight) || 60, Math.ceil(lines) * 15 + 10));
  for (const [key, kind] of [['steps', 'Step'], ['assertions', 'Check']]) {
    const observed = new Map((r[key] || []).map(s => [s.id, s]));
    for (const s of c[key]) {
      const a = observed.get(s.id);
      detailRows.push([c.id, s.id, kind, s.text, a ? labels[a.status] : 'Not recorded', a?.actual || (legacy ? 'Old record was not split per item; no result is invented.' : ''), (a?.evidence || []).join('\n')]);
    }
  }
  for (const [i, a] of (r.attempts || []).entries()) historyRows.push([c.id, i + 1, labels[a.status], a.actual || '', a.reason || '', (a.evidence || []).join('\n'), a.at ? new Date(a.at) : null]);
}
sheet.getRange(`AA5:AA${values.length}`).setNumberFormat('yyyy-mm-dd hh:mm:ss');
sheet.getRange(`P5:P${values.length}`).conditionalFormats.deleteAll();
for (const [text, fill, color] of [['Pass', '#DCF5E8', '#12603A'], ['Fail', '#FCE3E1', '#9B2424'], ['Blocked', '#FFF0C5', '#8A520B'], ['Partial', '#FFF6DB', '#75520C']]) sheet.getRange(`P5:P${values.length}`).conditionalFormats.add('containsText', { text, format: { fill, font: { color, bold: true } } });
const overview = wb.worksheets.getItem('Overview');
// Rebuild ranges after appended or reordered cases, including rows added outside
// the original Excel table. Never rely on the master's cached summary values.
const lastRow = Math.max(...rows.values());
for (const table of [...sheet.tables.items]) table.delete();
sheet.tables.add(`A4:AC${lastRow}`, true, 'TestCases').showFilterButton = true;
overview.getRange('B5').formulas = [[`=COUNTA('Test Cases'!A5:A${lastRow})`]];
['Pass', 'Fail', 'Blocked', 'Not executed', 'Partial', 'Not applicable'].forEach((status, i) => overview.getRange(`B${6 + i}`).formulas = [[`=COUNTIFS('Test Cases'!P5:P${lastRow},"${status}")`]]);
overview.getRange('A2').values = [['AnetVision Customer Journey Test Results']];
overview.getRange('B14:B17').values = [[meta.legacyImport ? 'Historical records rearranged; the device was not retested against this XLSX version.' : 'Executed against the frozen XLSX; results are matched by case ID.'], ['Filter Execution status in Test Cases to see actual results, reasons, failed steps and evidence.'], ['Record times are UTC; historical migrations have no per-case execution time and stay empty.'], [`Casebook version ${suite.version}; device version ${meta.deviceVersion}`]];
overview.getRange('B36').values = [['Execution results']];
overview.getRange('A41:B43').values = [['Version under test', meta.deviceVersion], ['Original workbook SHA-256', meta.workbookSha256], ['Results generated at (UTC)', new Date()]];
overview.getRange('B43').setNumberFormat('yyyy-mm-dd hh:mm:ss');
overview.getRange('A41:B43').format = { font: { name: 'Calibri', size: 10, color: '#24334A' }, rowHeight: 32, wrapText: true };
function addDetails(name, headers, body, widths) {
  const s = wb.worksheets.add(name); s.showGridLines = false;
  s.getRange('A2').values = [[name]];
  s.getRange('A2').format.font = { name: 'Calibri', size: 15, bold: true, color: '#183153' };
  const data = body.length ? body : [headers.map(() => '')];
  s.getRange(`A4:${col(headers.length)}${data.length + 4}`).values = [headers, ...data.map(row => row.map(literal))];
  s.getRange(`A4:${col(headers.length)}${data.length + 4}`).format = { font: { name: 'Calibri', size: 10, color: '#24334A' }, verticalAlignment: 'top', wrapText: true };
  s.getRange(`A4:${col(headers.length)}4`).format = { fill: '#253F63', font: { name: 'Calibri', size: 10, color: '#FFFFFF', bold: true }, rowHeight: 34 };
  widths.forEach((w, i) => s.getRange(`${col(i + 1)}4:${col(i + 1)}${data.length + 4}`).format.columnWidth = w);
  for (let i = 0; i < data.length; i++) {
    const lines = Math.max(...data[i].map((v, c) => String(v ?? '').split('\n').reduce((sum, line) => sum + Math.max(1, Math.ceil([...line].reduce((n, ch) => n + (ch.charCodeAt(0) > 255 ? 1.8 : 1), 0) / (widths[c] - 2))), 0)));
    s.getRange(`A${i + 5}:${col(headers.length)}${i + 5}`).format.rowHeight = Math.min(390, Math.max(34, lines * 15 + 8));
  }
  s.freezePanes.freezeRows(4); s.freezePanes.freezeColumns(2);
  s.tables.add(`A4:${col(headers.length)}${data.length + 4}`, true, { 'Step and Check Results': 'ExecutionChecks', 'Retest History': 'ExecutionHistory', 'Causes and Follow-up': 'CaseExplanations' }[name]).showFilterButton = true;
  return s;
}
addDetails('Step and Check Results', ['Case ID', 'Check ID', 'Kind', 'Action or expectation', 'Result', 'Actual result', 'Evidence'], detailRows, [18, 42, 14, 100, 16, 70, 55]);
if (historyRows.length) addDetails('Retest History', ['Case ID', 'Attempt', 'Result', 'Actual result', 'Reason', 'Evidence', 'Recorded at (UTC)'], historyRows, [18, 14, 16, 60, 65, 55, 26]).getRange(`G5:G${historyRows.length + 4}`).setNumberFormat('yyyy-mm-dd hh:mm:ss');
if (analysisRows.length) {
  addDetails('Causes and Follow-up', ['Case ID', 'Test item', 'Status', 'Cause category', 'Why it did not pass', 'Checks still missing', 'Concrete next action', 'Owner', 'Certainty', 'Condition check (not automatic attribution)', 'Case improvement', 'Analysis evidence'], analysisRows, [17, 32, 15, 28, 72, 72, 75, 28, 27, 65, 60, 45]);
  overview.getRange('A45:B47').values = [['Where to read causes', 'See "Causes and Follow-up": each item lists the cause, missing checks, next step, owner and evidence.'], ['Analysis boundary', 'CONFIRMED = supported by evidence; PARTLY_CONFIRMED = partly supported; UNKNOWN = the original record does not state the root cause, do not guess.'], ['Not passed and not analysed', analysisRows.filter(r => r[3] === 'Not analysed yet').length]];
  overview.getRange('A45:B47').format = { font: { name: 'Calibri', size: 10, color: '#24334A' }, rowHeight: 46, wrapText: true };
  overview.getRange('A48:B49').values = [['Historical stop cause unconfirmed', analysisRows.filter(r => r[8] === 'UNKNOWN').length], ['Conclusion boundary', 'Added cause notes and retest plans are not a new measurement; the original status is kept. A potential resource gap is not automatically treated as the root cause of a block.']];
  overview.getRange('A48:B49').format = { font: { name: 'Calibri', size: 10, color: '#24334A' }, rowHeight: 46, wrapText: true };
}
wb.recalculate();
if (overview.getRange('B5').values[0][0] !== ids.length) throw new Error('Workbook total formula mismatch');
for (const [key, row] of Object.entries({ PASS: 6, FAIL: 7, BLOCKED: 8, NOT_EXECUTED: 9, PARTIAL: 10, NOT_APPLICABLE: 11 })) if (overview.getRange(`B${row}`).values[0][0] !== counts[key]) throw new Error('Workbook status formula mismatch: ' + key);
const output = path.join(run, 'AnetVision-Per-Case-Test-Results.xlsx');
const temporary = path.join(run, 'results-export.tmp.xlsx');
await (await SpreadsheetFile.exportXlsx(wb)).save(temporary);
await fs.rename(temporary, output);
console.log(JSON.stringify({ output, cases: ids.length, counts, checks: detailRows.length }));
