export function renderAccuracyHtml(summary) {
  const taskRows = (summary.tasks ?? []).map((task) => `<tr>
    <td>${escapeHtml(task.displayName)}<br><span class="note">${escapeHtml(task.id)}</span></td>
    <td>${escapeHtml(task.kind)}</td>
    <td>${escapeHtml(task.algorithmId)}</td>
    <td>${escapeHtml(task.algorithmCode)}</td>
    <td>${escapeHtml(task.configSource)}<br><span class="note">${escapeHtml(shortHashes(task.taskConfigHashes))}</span></td>
    <td>${formatMetric(task.positive)}</td>
    <td>${formatMetric(task.negative)}</td>
    <td>${formatRate(task.falsePositiveRate)}</td>
    <td>${escapeHtml(task.errors ?? 0)}</td>
    <td>${formatCoverage(task.coverage)}</td>
  </tr>`).join('\n');
  const taskNames = new Map((summary.tasks ?? []).map((task) => [task.id, task.displayName]));
  const caseRows = (summary.cases ?? []).map((item) => `<tr>
    <td>${escapeHtml(item.id)}</td>
    <td>${escapeHtml(taskNames.get(item.task) ?? item.task)}<br><span class="note">${escapeHtml(item.task)}</span></td>
    <td>${escapeHtml(item.eventCount ?? '—')}</td>
    <td class="${statusClass(item.status)}">${escapeHtml(item.status)}</td>
    <td>${renderArtifacts(item.alertArtifacts)}</td>
  </tr>`).join('\n');
  const reasons = [
    ...(summary.executionReasons ?? []).map((reason) => `Execution: ${reason}`),
  ];
  const reasonHtml = reasons.length
    ? `<ul>${reasons.map((reason) => `<li>${escapeHtml(reason)}</li>`).join('')}</ul>`
    : '<p>No execution issues.</p>';
  const performance = renderPerformance(summary.performance);
  const execution = summary.execution ?? {};
  const metrics = summary.metrics ?? {};
  const coverage = metrics.coverage ?? {};
  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <meta http-equiv="Content-Security-Policy" content="default-src 'self'; img-src 'self' data:; style-src 'unsafe-inline'; object-src 'none'">
  <title>AnetVision Video Sample Algorithm Evaluation</title>
  <style>
    body{font-family:system-ui,-apple-system,sans-serif;margin:24px;color:#1f2937;max-width:1280px}
    h1{font-size:24px}h2{font-size:18px;margin-top:28px;border-left:4px solid #2563eb;padding-left:8px}
    .meta{background:#f8fafc;border:1px solid #e2e8f0;border-radius:6px;padding:12px;line-height:1.7}
    .metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px}.card{border:1px solid #cbd5e1;border-radius:6px;padding:12px}
    table{border-collapse:collapse;width:100%;font-size:13px}th,td{border:1px solid #cbd5e1;padding:7px;text-align:center}
    th{background:#f1f5f9}.pass,.completed{color:#15803d}.fail{color:#b91c1c}.blocked,.flaky,.error{color:#b45309}.not-evaluated{color:#475569}
    img.alarm{max-width:140px;max-height:96px;border:1px solid #cbd5e1}
    .note{font-size:12px;color:#64748b}
  </style>
</head>
<body>
  <h1>AnetVision Video Sample Algorithm Evaluation</h1>
  <div class="meta">
    <b>Suite</b>: ${escapeHtml(summary.suite?.displayName ?? summary.suite?.id ?? '?')} <span class="note">(${escapeHtml(summary.suite?.id ?? '?')})</span><br>
    <b>Profile</b>: ${escapeHtml(execution.profile ?? '?')} &nbsp; <b>Concurrency</b>: ${escapeHtml(execution.concurrency ?? '?')}<br>
    <b>Selected samples</b>: ${escapeHtml(execution.selection?.count ?? '?')}<br>
    <b>Target chip</b>: ${escapeHtml(summary.suite?.targetChip ?? '?')} &nbsp; <b>Video protocol</b>: ${escapeHtml(summary.suite?.sourceMode ?? '?')}<br>
    <b>Wall-clock time</b>: ${formatDuration(summary.wallDurationMs)} &nbsp; <b>Active time</b>: ${formatDuration(summary.activeDurationMs)} &nbsp; <b>Admission time</b>: ${formatDuration(summary.admissionMs)}<br>
    <b>Execution outcome</b>: <span class="${statusClass(summary.executionOutcome)}">${escapeHtml(summary.executionOutcome ?? '?')}</span><br>
    <b>Result version</b>: protocol ${escapeHtml(summary.protocolVersion ?? '?')}
  </div>
	  <p class="note">This report measures event-level samples; it does not represent frame-level Precision, Recall, F1 or mAP. FAIL is an algorithm measurement result; ERROR is shown separately and is excluded from the hit-rate denominator.</p>
  <h2>Overall Metrics</h2>
  <div class="metrics">
    <div class="card"><b>Micro</b><br>Positive hit: ${formatRate(metrics.micro?.positiveHitRate)}<br>Negative no-alarm: ${formatRate(metrics.micro?.negativeCleanRate)}<br>False alarm rate: ${formatRate(metrics.micro?.negativeFalsePositiveRate)}</div>
    <div class="card"><b>Macro</b><br>Positive hit: ${formatRate(metrics.macro?.positiveHitRate)}<br>Negative no-alarm: ${formatRate(metrics.macro?.negativeCleanRate)}<br>False alarm rate: ${formatRate(metrics.macro?.negativeFalsePositiveRate)}</div>
    <div class="card"><b>Coverage</b><br>Tasks: ${escapeHtml(coverage.taskCount ?? 0)}<br>Missing positives: ${escapeHtml((coverage.missingPositiveTasks ?? []).join(', ') || 'none')}<br>Missing negatives: ${escapeHtml((coverage.missingNegativeTasks ?? []).join(', ') || 'none')}</div>
  </div>
  <h2>Algorithm Summary</h2>
	  <table><thead><tr><th>Task</th><th>Type</th><th>Algorithm ID</th><th>Algorithm Code</th><th>Config</th><th>Positive hit</th><th>Negative no-alarm</th><th>False alarm rate</th><th>ERROR</th><th>Coverage</th></tr></thead>
  <tbody>${taskRows}</tbody></table>
  ${performance}
  <h2>Case Details</h2>
  <table><thead><tr><th>Case</th><th>Task</th><th>Events</th><th>Status</th><th>Alarm images</th></tr></thead>
  <tbody>${caseRows}</tbody></table>
  <h2>Basis for Conclusion</h2>${reasonHtml}
</body>
</html>\n`;
}

export function renderThresholdDiagnosticHtml(diagnostic) {
  const rows = diagnostic.points.map((point) => `<tr>
    <td>${escapeHtml(point.threshold)}</td>
    <td class="${statusClass(point.status)}">${escapeHtml(point.status)}</td>
    <td>${escapeHtml(point.trialStatuses.join(', '))}</td>
  </tr>`).join('\n');
  const reasons = diagnostic.executionReasons.length
    ? `<ul>${diagnostic.executionReasons.map((reason) => `<li>${escapeHtml(reason)}</li>`).join('')}</ul>`
    : '<p>No execution blocks.</p>';
  return `<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'self'; style-src 'unsafe-inline'; object-src 'none'">
<title>AnetVision Threshold Diagnostic</title><style>body{font-family:system-ui,sans-serif;margin:24px;color:#1f2937;max-width:960px}table{border-collapse:collapse;width:100%}th,td{border:1px solid #cbd5e1;padding:8px;text-align:center}th{background:#f1f5f9}.stable-pass{color:#15803d}.stable-fail,.error{color:#b91c1c}.flaky,.blocked{color:#b45309}.note{color:#64748b}</style></head>
<body><h1>AnetVision Threshold Diagnostic</h1>
<p><b>Case</b>: ${escapeHtml(diagnostic.caseId)} &nbsp; <b>Execution outcome</b>: ${escapeHtml(diagnostic.executionOutcome)}</p>
<p class="note">Parameters: ${escapeHtml(diagnostic.parameterKeys.join(', '))}. The diagnostic never changes the configuration or baseline automatically.</p>
<table><thead><tr><th>Threshold</th><th>Stable status</th><th>Trial status</th></tr></thead><tbody>${rows}</tbody></table>
<p><b>Stable pass</b>: ${escapeHtml(diagnostic.stablePassValues.join(', ') || 'none')}<br>
<b>Stable fail</b>: ${escapeHtml(diagnostic.stableFailValues.join(', ') || 'none')}<br>
<b>Flaky</b>: ${escapeHtml(diagnostic.flakyValues.join(', ') || 'none')}</p>
<h2>Execution Basis</h2>${reasons}</body></html>\n`;
}

function renderPerformance(performance) {
  if (!performance || performance.timedTrialCount === 0) return '';
  const rows = [
    ['trialTotal', performance.trialDurationMs],
    ...Object.entries(performance.stages ?? {}),
  ].filter(([, metric]) => metric).map(([name, metric]) => `<tr>
    <td>${escapeHtml(name)}</td><td>${escapeHtml(metric.count)}</td><td>${formatDuration(metric.total)}</td>
    <td>${formatDuration(metric.mean)}</td><td>${formatDuration(metric.p50)}</td>
    <td>${formatDuration(metric.p90)}</td><td>${formatDuration(metric.max)}</td>
  </tr>`).join('');
  const observation = performance.observation ?? {};
  return `<h2>Execution Time</h2>
  <p class="note">Timed trials: ${escapeHtml(performance.timedTrialCount)}/${escapeHtml(performance.trialCount)}; stopped early: ${escapeHtml(observation.earlyStopped ?? 0)}; observation time saved: ${formatDuration(observation.savedMs)}</p>
  <table><thead><tr><th>Stage</th><th>Trials</th><th>Total</th><th>Mean</th><th>P50</th><th>P90</th><th>Max</th></tr></thead>
  <tbody>${rows}</tbody></table>`;
}

export function formatDuration(value) {
  if (value == null || !Number.isFinite(Number(value))) return '—';
  const milliseconds = Math.max(0, Number(value));
  if (milliseconds < 1000) return `${milliseconds.toFixed(0)} ms`;
  const totalSeconds = Math.round(milliseconds / 1000);
  if (totalSeconds < 60) return `${(milliseconds / 1000).toFixed(2)} s`;
  const hours = Math.floor(totalSeconds / 3600);
  const minutes = Math.floor((totalSeconds % 3600) / 60);
  const seconds = totalSeconds % 60;
  return [
    hours ? `${hours} h` : null,
    minutes ? `${minutes} min` : null,
    seconds || (!hours && !minutes) ? `${seconds} s` : null,
  ].filter(Boolean).join(' ');
}

export function escapeHtml(value) {
  return String(value ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

function formatMetric(metric) {
  if (!metric || metric.total === 0 || metric.rate == null) return '—';
  return `${escapeHtml(metric.passed)}/${escapeHtml(metric.total)} (${(metric.rate * 100).toFixed(1)}%)`;
}

function formatRate(value) {
  return value == null || !Number.isFinite(Number(value)) ? '—' : `${(Number(value) * 100).toFixed(1)}%`;
}

function formatCoverage(coverage) {
  if (!coverage) return '—';
  return `positive: ${coverage.positive ? 'yes' : 'no'} / negative: ${coverage.negative ? 'yes' : 'no'}`;
}

function shortHashes(values) {
  return (values ?? []).map((value) => String(value).slice(0, 12)).join(', ') || '—';
}

function statusClass(status) {
  const normalized = String(status ?? '').toLowerCase().replaceAll('_', '-').replace(/[^a-z-]/gu, '');
  return normalized || 'blocked';
}

function renderArtifacts(artifacts) {
  const safe = (artifacts ?? []).filter((artifact) =>
    /^artifacts\/alerts\/[a-f0-9]{64}\.(?:jpg|png|webp|gif)$/u.test(String(artifact?.path ?? '')));
  if (!safe.length) return '—';
  return safe.slice(0, 6).map((artifact) =>
    `<a href="${escapeHtml(artifact.path)}" target="_blank" rel="noopener noreferrer"><img class="alarm" src="${escapeHtml(artifact.path)}" alt="Alarm image"></a>`).join(' ');
}
