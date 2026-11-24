import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const repositoryRoot = path.resolve(here, '..');
const defaultSourceRoot = path.join(repositoryRoot, 'docs', 'benchmarks', 'scenario-bench', 'v1.1');
const defaultOutputRoot = path.join(repositoryRoot, 'docs', '.vitepress', 'dist', 'benchmarks', 'scenario-bench', 'v1.1');

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const options = parseArgs(process.argv.slice(2));
  if (options.writeSourceChecksums) {
    const sourceRoot = path.resolve(options.sourceRoot ?? defaultSourceRoot);
    writeChecksums(sourceRoot);
    console.log(`Updated canonical source checksums in ${path.relative(repositoryRoot, sourceRoot)}.`);
    process.exit(0);
  }
  const result = generateBenchmarkPages(options);
  console.log(
    `Generated ${result.reportCount} benchmark reports for ${result.platformCount} platforms and ` +
    `${result.caseCount} canonical cases in ${path.relative(repositoryRoot, result.outputRoot) || '.'}.`,
  );
}

export function generateBenchmarkPages({ sourceRoot = defaultSourceRoot, outputRoot = defaultOutputRoot } = {}) {
  sourceRoot = path.resolve(sourceRoot);
  outputRoot = path.resolve(outputRoot);
  if (sourceRoot === outputRoot) throw new Error('benchmark pages must be generated outside the canonical source directory');
  if (!fs.existsSync(sourceRoot)) throw new Error(`canonical benchmark source is missing: ${sourceRoot}`);

  const manifest = readJson(path.join(sourceRoot, 'release-manifest.json'));
  const platformDefs = Array.isArray(manifest.platforms) ? manifest.platforms : [];
  const platformIds = platformDefs.map((definition) => definition.id);
  fs.mkdirSync(outputRoot, { recursive: true });
  copyCanonicalAssets(sourceRoot, outputRoot, platformIds);

  const platforms = platformDefs.map((definition) => loadPlatform(sourceRoot, definition));
  const vlm = readJson(path.join(sourceRoot, 'results', 'vlm-observations.json'));
  const vlmByPlatform = new Map(vlm.observations.map((item) => [item.platformId, item]));
  const longRun = readJson(path.join(sourceRoot, 'results', 'dual-cv-72h.json'));
  const longRunByPlatform = new Map(longRun.observations.map((item) => [item.platformId, item]));
  const caseCount = platforms.reduce((count, item) => count + item.cases.length, 0);
  let reportCount = 0;

  removeGeneratedPages(outputRoot, platforms.map((item) => item.id));
  writeDerivedIndexes(outputRoot, manifest, platforms, vlm, longRun);

  writeReport(outputRoot, `report.html`, renderRootReport(manifest, platforms, vlmByPlatform, longRun));
  writeReport(outputRoot, `results/dual-cv-72h/report.html`, renderLongRunReport(longRun, platforms));
  reportCount += 2;

  for (const platform of platforms) {
    const longRunObservation = longRunByPlatform.get(platform.id);
    writeReport(
      outputRoot,
      `results/${platform.id}/report.html`,
      renderPlatformReport(manifest, platform, vlmByPlatform.get(platform.id), longRunObservation),
    );
    writeReport(outputRoot, `results/${platform.id}/cases/report.html`, renderCaseIndex(platform));
    writeReport(outputRoot, `results/${platform.id}/single-workload/report.html`, renderSingleWorkloadReport(manifest, platform));
    writeReport(outputRoot, `results/${platform.id}/concurrent-mixed/report.html`, renderConcurrentMixedReport(platform));
    reportCount += 4;

    if (longRunObservation) {
      writeReport(
        outputRoot,
        `results/${platform.id}/dual-cv-72h/report.html`,
        renderPlatformLongRunReport(longRun, platform, longRunObservation),
      );
      reportCount += 1;
    }

    const observation = vlmByPlatform.get(platform.id);
    if (observation) {
      writeReport(
        outputRoot,
        `results/${platform.id}/vlm-observation/report.html`,
        renderVlmReport(platform, observation, vlm),
      );
      reportCount += 1;
    }

    for (const benchmarkCase of platform.cases) {
      writeReport(
        outputRoot,
        `results/${platform.id}/cases/${benchmarkCase.caseId}/report.html`,
        renderCaseReport(platform, benchmarkCase),
      );
      reportCount += 1;
    }
  }

  writeChecksums(outputRoot);
  return { outputRoot, reportCount, platformCount: platforms.length, caseCount };
}

function loadPlatform(sourceRoot, definition) {
  const id = definition.id;
  const canonical = readJson(path.join(sourceRoot, 'results', id, 'cases.json'));
  const environment = readJson(path.join(sourceRoot, 'environments', `${id}.json`));
  return {
    id,
    name: canonical.platform,
    scope: canonical.scope,
    cases: canonical.cases,
    gates: canonical.gates,
    environment,
  };
}

function writeDerivedIndexes(outputRoot, manifest, platforms, vlm, longRun) {
  const resultsRoot = path.join(outputRoot, 'results');
  const vlmPlatformIds = new Set(vlm.observations.map((item) => item.platformId));
  const longRunByPlatform = new Map(longRun.observations.map((item) => [item.platformId, item]));
  writeJson(path.join(resultsRoot, 'index.json'), {
    schemaVersion: 3,
    benchmark: 'AnetVision 1.1 Multi-Platform Video Analytics Benchmark',
    publicationStatus: manifest.release.publicationState,
    manifest: '../release-manifest.json',
    generatedAt: manifest.release.frozenAt,
    primaryClaim: 'observed short-run local-loop capacity boundary',
    caseCount: platforms.reduce((count, platform) => count + platform.cases.length, 0),
    longRun: {
      canonical: 'dual-cv-72h.json',
      report: 'dual-cv-72h/report.html',
      claimClass: longRun.claim.class,
    },
    platforms: platforms.map((platform) => ({
      platformId: platform.id,
      platform: platform.name,
      scope: platform.scope,
      environment: `../environments/${platform.id}.json`,
      models: `../models/${platform.id}.json`,
      cases: `${platform.id}/cases.json`,
      report: `${platform.id}/report.html`,
      vlmObservation: vlmPlatformIds.has(platform.id) ? 'vlm-observations.json' : null,
      longRunObservation: longRunByPlatform.has(platform.id) ? 'dual-cv-72h.json' : null,
      longRunReport: longRunByPlatform.has(platform.id) ? `${platform.id}/dual-cv-72h/report.html` : null,
    })),
  });

  const globalCases = [];
  for (const platform of platforms) {
    const cases = platform.cases.map((item) => ({
      platformId: platform.id,
      platform: platform.name,
      caseId: item.caseId,
      sourceCaseId: item.sourceCaseId,
      workload: item.workload,
      targetFps: item.targetFps,
      configuredChannels: item.configuredChannels,
      outcome: item.outcome,
      boundaryKind: item.boundaryKind,
      lastPassingChannels: item.lastPassingChannels,
      canonical: `${platform.id}/cases.json`,
      report: `${platform.id}/cases/${item.caseId}/report.html`,
    }));
    globalCases.push(...cases);
    writeJson(path.join(resultsRoot, platform.id, 'cases', 'index.json'), {
      schemaVersion: 3,
      platformId: platform.id,
      caseCount: cases.length,
      canonical: '../cases.json',
      cases: cases.map(({
        platformId: unusedId,
        platform: unusedName,
        canonical: unusedCanonical,
        report: unusedReport,
        ...item
      }) => ({
        ...item,
        report: `${item.caseId}/report.html`,
      })),
    });
  }
  writeJson(path.join(resultsRoot, 'cases.json'), {
    schemaVersion: 3,
    benchmark: 'AnetVision 1.1 small-model capacity benchmark',
    caseCount: globalCases.length,
    cases: globalCases,
  });

  writeJson(path.join(resultsRoot, 'workload-matrix.json'), {
    schemaVersion: 3,
    publicationStatus: manifest.release.publicationState,
    interpretation: {
      singleWorkload: 'last passing short-run channel count under enabled CV gates',
      concurrentMixed: 'highest configured short-run point passed; observed lower bound only',
      vlm: 'exact short-run boundary from the executed 80% FPS gate after task-local readiness at each added route',
      longRun: 'configured dual-CV workload completed a controlled 72-hour local-loop observation; this is not a capacity, RTSP-resilience, production-profile, or product-release claim',
      bindingBlocked: 'the next configured channel was blocked during task binding before measurement',
      storageBlocked: 'the expansion run was blocked before measurement by its storage precondition',
    },
    platforms: platforms.map((platform) => ({
      platformId: platform.id,
      platform: platform.name,
      scope: platform.scope,
      singleWorkload: platform.cases.filter((item) => item.workload !== 'concurrent-mixed').map(matrixEntry),
      concurrentMixed: platform.cases.filter((item) => item.workload === 'concurrent-mixed').map(matrixEntry),
    })),
    vlmEvidenceStatus: vlm.evidenceStatus,
    vlmValidation: {
      claim: vlm.claim,
      protocol: vlm.protocol,
      endToEndAcceptance: vlm.endToEndAcceptance,
      platforms: platforms.map((platform) => {
        const observation = vlm.observations.find((item) => item.platformId === platform.id);
        return {
          platformId: platform.id,
          capacityBoundary: observation?.capacityBoundary ?? null,
        };
      }),
    },
    longRunObservation: {
      canonical: 'dual-cv-72h.json',
      evidenceStatus: longRun.evidenceStatus,
      claim: longRun.claim,
      window: longRun.window,
      workload: longRun.workload,
      executionPolicy: longRun.executionPolicy,
      platforms: platforms.map((platform) => {
        const observation = longRunByPlatform.get(platform.id);
        return {
          platformId: platform.id,
          configuredChannels: observation?.configuredChannels ?? null,
          businessTaskBindings: observation?.businessTaskBindings ?? null,
          observedSamples: observation?.samples?.observed ?? null,
          minimumFps: observation?.fps?.minimum ?? null,
          averageFps: observation?.fps?.average ?? null,
          diskTrendPercent: observation?.diskTrendPercent ?? null,
          monitorIntegrityPass: observation?.integrity?.monitorPass ?? null,
          publicationPass: observation?.integrity?.publicationPass ?? null,
          status: observation?.status ?? null,
          report: observation ? `${platform.id}/dual-cv-72h/report.html` : null,
        };
      }),
    },
  });
}

function renderBenchmarkScope() {
  return 'Benchmark scope: small-model capacity results come from 30-second local-loop steps, VLM performance from formal 60-second gated steps, and the separate 72-hour test covers the listed fixed-channel profiles under controlled local-loop input. See the methodology for complete conditions.';
}

function renderLongRunScope(linkedEvidence = false) {
  if (linkedEvidence) {
    return 'Scope: Results apply to the listed channel counts and controlled local-loop input; maximum capacity, RTSP resilience, and restart recovery were not measured in this run. See the multi-platform evidence notes and methodology for complete execution conditions.';
  }
  return 'Scope: Results apply to the listed channel counts and controlled local-loop input; maximum capacity, RTSP resilience, and restart recovery were not measured in this run. See the evidence notes and methodology for complete execution conditions.';
}

function renderVlmScope() {
  return 'Scope: the validated VLM performance boundary comes from 60-second short-run steps. Each added route passes task-local readiness before the executed 0.1 FPS-per-channel, 80% achievement gate. This is not maximum-capacity, long-run, or production-profile certification.';
}

function renderRootReport(manifest, platforms, vlmByPlatform, longRun) {
  const targetFpsValues = manifest.controls.smallModelTargetFps;
  const longRunByPlatform = new Map(longRun.observations.map((item) => [item.platformId, item]));
  const mixedRows = platforms.map((platform) => {
    const item = findWorkloadCase(platform, 'concurrent-mixed');
    const passingTaskBindings = item.lastPassingChannels * 2;
    return [
      platformLabel(platform),
      'Person detection + no-safety-helmet analysis',
      3,
      item.targetFps,
      displayBoundary(item),
      `${passingTaskBindings}/${passingTaskBindings}`,
    ];
  });
  const singleRows = platforms.flatMap((platform) => ['person-detector', 'no-safety-helmet-analysis'].map((workload) => [
    platform.name,
    workloadLabel(workload),
    ...targetFpsValues.map((fps) => displayBoundary(findCase(platform, workload, fps))),
  ]));
  const validationProtocol = manifest.evidence?.vlmValidation;
  const vlmRows = platforms.map((platform) => {
    const item = vlmByPlatform.get(platform.id);
    if (!item) {
      return [platform.name, '—', '—', '—', 'Outside this VLM validation'];
    }
    return [
      platform.name,
      value(validationProtocol?.targetFpsPerChannel),
      percent(validationProtocol?.minimumActiveRouteFpsRatio),
      value(item.capacityBoundary?.verifiedPassingChannels),
      capacityBoundaryReason(item),
    ];
  });
  const environmentRows = platforms.map((platform) => [
    platform.name,
    platform.environment.deviceDescription,
    platform.environment.os,
    `${platform.environment.runtime.inference}; ${platform.environment.runtime.media}`,
    platform.environment.anetVisionInstalledVersion,
  ]);
  const linksRows = platforms.map((platform) => [
    platformLabel(platform),
    link(`results/${platform.id}/report.html`, 'Platform overview'),
    link(`results/${platform.id}/cases/report.html`, `${platform.cases.length} cases`),
    link(`results/${platform.id}/single-workload/report.html`, 'Single-task'),
    link(`results/${platform.id}/concurrent-mixed/report.html`, 'Mixed workload'),
    longRunByPlatform.has(platform.id)
      ? link(`results/${platform.id}/dual-cv-72h/report.html`, '72-hour long run')
      : '—',
    vlmByPlatform.has(platform.id) ? link(`results/${platform.id}/vlm-observation/report.html`, 'VLM') : '—',
  ]);
  const canonicalCaseCount = platforms.reduce((count, platform) => count + platform.cases.length, 0);

  const body = [
    `<h1>AnetVision 1.1 Multi-Platform Video Analytics Benchmark</h1>`,
    `<p class="lead">${platforms.map((platform) => platformLabel(platform)).join(' · ')}</p>`,
    `<p>This report publishes ${canonicalCaseCount} controlled small-model cases, four completed 72-hour fixed-profile results, and formal VLM validation results for ${vlmByPlatform.size} platforms.</p>`,
    notice(renderBenchmarkScope(), 'scope-note'),
    `<h2>Concurrent mixed-workload matrix</h2>`,
    `<p>Each channel contains two business tasks across three model stages: one person-detector stage plus detector and classifier stages for no-safety-helmet analysis.</p>`,
    table(
      ['Platform', 'Workload per channel', 'Model stages/ch', 'Target FPS/task', 'Passing channels', 'Business-task bindings'],
      mixedRows,
    ),
    `<h2>Single-task capacity matrix</h2>`,
    `<p>${boundaryLegend()}</p>`,
    table(
      ['Platform', 'Workload', ...targetFpsValues.map((fps) => `${fps} FPS`)],
      singleRows,
    ),
    `<h2>72-hour controlled long-run observation</h2>`,
    `<p>All four platforms completed the configured dual-CV local-loop workload for 72 hours at 5 FPS per task.</p>`,
    table(
      longRunMatrixHeaders(),
      longRunMatrixRows(platforms, longRunByPlatform, 'results/', longRun.workload.targetFpsPerTask),
    ),
    `<p>${anchor(`results/dual-cv-72h/report.html`, 'Open the 72-hour multi-platform report')} · ${anchor('results/dual-cv-72h.json', 'canonical data')}</p>`,
  ];

  body.push(
    `<h2>Validated VLM performance</h2>`,
    `<p>All three platforms use one protocol, with the 80% throughput threshold participating directly in runtime PASS/FAIL.</p>`,
    table(['Platform', 'Target FPS/ch', 'Executed gate', 'Last passing channels', 'First failure'], vlmRows),
    `<p>BM1688, CV186X, and RK3576 also pass model load, task creation, valid inference, event/alarm output, and task recovery after service restart, each on the same fixed candidate package as its capacity run. AnetVision 1.1 supports VLM on all three platforms within the recorded package, model, and protocol scope.</p>`,
    `<h2>Evidence entry points</h2>`,
    table(['Platform', 'Overview', 'Cases', 'Single-task', 'Mixed workload', '72-hour', 'VLM'], linksRows),
    `<h2>Test environment</h2>`,
    table(['Platform', 'Device', 'OS', 'Runtime / media', 'AnetVision'], environmentRows),
    `<h2>Method and reproduction</h2>`,
    `<ul><li>Small-model source: <code>${escapeHtml(manifest.sourceBaseline.commit)}</code></li>` +
      `<li>VLM source: <code>${escapeHtml(manifest.evidence?.vlmRefresh?.sourceCommit ?? '—')}</code> · ${anchor('results/vlm-observations.json', 'VLM canonical data')}</li>` +
      `<li>72-hour source: <code>${escapeHtml(longRun.source.commit)}</code> · ${anchor('results/dual-cv-72h.json', 'long-run canonical data')}</li>` +
      `<li>Controlled input SHA-256: <code>${escapeHtml(manifest.dataset.sha256)}</code></li>` +
      `<li>Four small-model canonical case datasets, one VLM canonical dataset, and one 72-hour long-run canonical dataset are the machine-readable sources of truth; HTML, indexes, and matrices are generated at build time.</li></ul>`,
  );

  return page('AnetVision 1.1 Multi-Platform Benchmark', rootNav(), body.join(''));
}

function renderPlatformReport(manifest, platform, observation, longRunObservation) {
  const targetFpsValues = manifest.controls.smallModelTargetFps;
  const singleRows = ['person-detector', 'no-safety-helmet-analysis'].map((workload) => [
    workloadLabel(workload),
    ...targetFpsValues.map((fps) => displayBoundary(findCase(platform, workload, fps))),
  ]);
  const mixed = findWorkloadCase(platform, 'concurrent-mixed');
  const body = [
    `<h1>${escapeHtml(platform.name)} · Short-run capacity overview</h1>`,
    notice('All values are bound to the controlled local-loop input, 30-second step window, and preview-disabled conditions in this report.'),
    `<h2>Concurrent mixed workload</h2>`,
    table(
      ['Workload', 'Model stages/ch', 'Target FPS/task', 'Observed boundary', 'Configured maximum'],
      [[workloadLabel(mixed.workload), 3, mixed.targetFps, displayBoundary(mixed), mixed.configuredChannels]],
    ),
    `<h2>Single-task workloads</h2>`,
    `<p>${boundaryLegend()}</p>`,
    table(['Workload', ...targetFpsValues.map((fps) => `${fps} FPS`)], singleRows),
    `<h2>Environment</h2>`,
    table(['Device', 'Architecture', 'OS', 'Inference runtime', 'Media path', 'AnetVision'], [[
      platform.environment.deviceDescription,
      platform.environment.architecture,
      platform.environment.os,
      platform.environment.runtime.inference,
      platform.environment.runtime.media,
      platform.environment.anetVisionInstalledVersion,
    ]]),
    `<h2>Detailed results</h2>`,
    `<ul><li>${anchor(`cases/report.html`, `${platform.cases.length} cases`)}</li>` +
      `<li>${anchor(`single-workload/report.html`, 'Single-task summary')}</li>` +
      `<li>${anchor(`concurrent-mixed/report.html`, 'Mixed-workload summary')}</li>` +
      (longRunObservation ? `<li>${anchor(`dual-cv-72h/report.html`, '72-hour dual-CV long-run observation')}</li>` : '') +
      (observation ? `<li>${anchor(`vlm-observation/report.html`, 'Validated VLM performance')}</li>` : '') +
      `</ul>`,
    `<p>Small-model test source: <code>${escapeHtml(manifest.sourceBaseline.commit)}</code></p>`,
  ];
  return page(`${platform.name} capacity overview`, platformNav(), body.join(''));
}

function renderCaseIndex(platform) {
  const rows = platform.cases.map((item) => [
    link(`${item.caseId}/report.html`, caseLabel(item)),
    workloadLabel(item.workload),
    item.targetFps,
    item.configuredChannels,
    displayBoundary(item),
    boundaryKindLabel(item.boundaryKind),
  ]);
  const body = `<h1>${escapeHtml(platform.name)} · Controlled cases</h1>` +
    notice('These pages are generated deterministically from one canonical JSON file; they are not additional data copies.') +
    table(['Case', 'Workload', 'Target FPS', 'Configured channels', 'Observed boundary', 'Boundary type'], rows);
  return page(`${platform.name} cases`, caseIndexNav(), body);
}

function renderSingleWorkloadReport(manifest, platform) {
  const sections = [];
  for (const workload of ['person-detector', 'no-safety-helmet-analysis']) {
    sections.push(`<h2>${escapeHtml(workloadLabel(workload))}</h2>`);
    for (const fps of manifest.controls.smallModelTargetFps) {
      const item = findCase(platform, workload, fps);
      if (!item) continue;
      sections.push(`<h3>${fps} FPS · ${escapeHtml(displayBoundary(item))}</h3>`, renderStepTable(item));
    }
  }
  const body = `<h1>${escapeHtml(platform.name)} · Single-task short-run capacity</h1>` +
    notice('Results are short-run capacity boundaries, not recommended production channel counts.') +
    sections.join('');
  return page(`${platform.name} single-task capacity`, workloadNav(), body);
}

function renderConcurrentMixedReport(platform) {
  const item = findWorkloadCase(platform, 'concurrent-mixed');
  const body = `<h1>${escapeHtml(platform.name)} · Concurrent mixed-workload observation</h1>` +
    notice(`Each channel runs person detection and two-stage no-safety-helmet analysis concurrently: two business tasks across three model stages, at ${item.targetFps} FPS per business task.`) +
    renderStepTable(item);
  return page(`${platform.name} concurrent mixed workload`, workloadNav(), body);
}

function renderLongRunReport(longRun, platforms) {
  const observations = new Map(longRun.observations.map((item) => [item.platformId, item]));
  const policy = longRun.integrityPolicy;
  const execution = longRun.executionPolicy;
  const firstObservation = longRun.observations[0];
  const maximumGap = Math.max(...longRun.observations.map((item) => item.samples.maximumGapSeconds));
  const body = `<h1>AnetVision 1.1 · 72-hour controlled long-run observation</h1>` +
    `<p class="lead">Person detection + no-safety-helmet analysis · local-loop input · 5 FPS/task</p>` +
    `<h2>Multi-platform results</h2>` +
    table(
      longRunMatrixHeaders(),
      longRunMatrixRows(platforms, observations, '../', longRun.workload.targetFpsPerTask),
    ) +
    `<p>All four fixed profiles completed with PASS, each retaining ${firstObservation.samples.observed}/${firstObservation.samples.expected} minute samples (${percent(firstObservation.samples.coverageRatio)} coverage). The maximum sampling gap was ${maximumGap} seconds, with zero observed discard, collection errors, missing task bindings, or open critical incidents.</p>` +
    notice(renderLongRunScope(), 'scope-note') +
    `<h2>Fixed protocol</h2>` +
    table(
      ['Item', 'Setting'],
      [
        ['Observation window', `${longRun.window.startedAt} — ${longRun.window.endedAt} (${longRun.window.durationHours} h)`],
        ['Evidence endpoint', 'one continuous 72-hour window; 24/48-hour intermediate milestones are not separately reported'],
        ['Sampling', `${longRun.window.sampleIntervalSeconds} s · ${longRun.window.expectedSamples} expected samples`],
        ['Integrity gates', `coverage ≥ ${percent(policy.minimumSampleCoverageRatio)} · boundary lag and maximum gap ≤ ${policy.maximumSamplingGapSeconds} s`],
        ['Workload', `${longRun.workload.businessTasksPerChannel} business tasks/ch · ${longRun.workload.modelStagesPerChannel} model stages/ch · ${longRun.workload.targetFpsPerTask} FPS/task`],
        ['Input', `${longRun.input.codec} ${longRun.input.width}×${longRun.input.height} @ ${longRun.input.sourceFps} FPS · SHA-256 ${longRun.input.sha256}`],
        ['Preview load', longRun.input.previewLoad ? 'enabled' : 'disabled'],
      ],
    ) +
    `<h2>Platform details</h2><ul>` +
    platforms.map((platform) => `<li>${anchor(`../${platform.id}/dual-cv-72h/report.html`, `${platform.name} · 72-hour report`)}</li>`).join('') +
    `</ul>` +
    `<details class="evidence-notes"><summary>Execution and evidence notes</summary><ul>` +
    `<li>Disk was observational during execution. The public projection threshold is ${execution.disk.projectionReportThresholdPercent}%, and the later ${execution.disk.futureSafeguardThresholdPercent}% safeguard applies only to future runs. BM1688 and CV186X stayed at 96%, RK3576 moved from 14% to 15%, and RV1126B moved from 46% to 47%.</li>` +
    `<li>Scheduled restart was disabled before launch on all four platforms. Each recorded 80 checks with no failure or corrective write and required no restoration; this establishes only control-variable continuity.</li>` +
    `<li>The ScenarioBench source snapshot is frozen, but the private controller files changed after the process started and no launch-time controller digest was emitted; frozen launch-time controller bytes are therefore not claimed.</li>` +
    `<li>The cleanup record reports zero remaining run-owned channels, restored layouts, and no cleanup errors, but no independent final-state sidecar was emitted; the cleanup conclusion is bound to that monitor record.</li>` +
    `<li>The canonical data records exact SHA-256 identities for the private run manifest, suite state, suite summary, projection tool, and each platform metrics, summary, report, restart-guard, and cleanup artifact.</li>` +
    `</ul></details>` +
    `<p>${anchor(`../dual-cv-72h.json`, 'Open canonical data')} · ${anchor(`../../methodology.md`, 'methodology')}</p>`;
  return page('AnetVision 1.1 72-hour long-run observation', longRunNav(), body);
}

function renderPlatformLongRunReport(longRun, platform, observation) {
  const samples = observation.samples;
  const telemetry = observation.telemetry;
  const resources = observation.observedResourcePeaksPercent;
  const disk = observation.diskTrendPercent;
  const body = `<h1>${escapeHtml(platform.name)} · 72-hour dual-CV long-run observation</h1>` +
    `<p class="lead">${observation.configuredChannels} channels · ${observation.businessTaskBindings} business-task bindings · ${longRun.workload.targetFpsPerTask} FPS/task</p>` +
    `<h2>Observation result</h2>` +
    table(
      ['Configured channels', 'Task bindings', 'Duration', 'Target FPS/task', 'Minimum / average / maximum FPS', 'Result'],
      [[observation.configuredChannels, observation.businessTaskBindings, `${longRun.window.durationHours} h`, longRun.workload.targetFpsPerTask, `${observation.fps.minimum} / ${observation.fps.average} / ${observation.fps.maximum}`, observation.status]],
    ) +
    notice(renderLongRunScope(true), 'scope-note') +
    `<h2>Sampling continuity and integrity</h2>` +
    table(
      ['Observed / expected samples', 'Coverage', 'First-sample lag', 'Final-sample lag', 'Maximum gap', 'Collector errors', 'Incomplete bindings', 'Missing binding telemetry', 'Open critical incidents', 'Integrity'],
      [[
        `${samples.observed} / ${samples.expected}`,
        percent(samples.coverageRatio),
        `${samples.firstSampleLagSeconds} s`,
        `${samples.finalSampleLagSeconds} s`,
        `${samples.maximumGapSeconds} s`,
        telemetry.collectorErrorSamples,
        telemetry.incompleteBindingSamples,
        telemetry.missingBindingSamples,
        telemetry.openCriticalIncidents,
        observation.integrity.monitorPass
          ? `PASS (${observation.integrity.monitorChecksPassed}/${observation.integrity.monitorChecksTotal})`
          : 'FAIL',
      ]],
    ) +
    `<h2>Workload and resources</h2>` +
    table(
      ['Maximum discard rate', 'Peak CPU', 'Peak memory', 'Disk first → last', 'Disk minimum / peak', 'Disk changes'],
      [[percent(telemetry.maximumDiscardRate), percentWhole(resources.cpu), percentWhole(resources.memory), `${percentWhole(disk.first)} → ${percentWhole(disk.last)}`, `${percentWhole(disk.minimum)} / ${percentWhole(disk.maximum)}`, disk.changes]],
    ) +
    `<h2>Provenance</h2>` +
    `<p>Source: <code>${escapeHtml(longRun.source.commit)}</code> · tree <code>${escapeHtml(longRun.source.tree)}</code></p>` +
    `<p>${anchor(`../../dual-cv-72h/report.html`, 'Multi-platform report and evidence notes')} · ${anchor(`../../dual-cv-72h.json`, 'canonical data')} · ${anchor(`../../../methodology.md`, 'methodology')}</p>`;
  return page(`${platform.name} 72-hour long-run observation`, platformLongRunNav(), body);
}

function longRunMatrixHeaders() {
  return ['Platform', 'Configured channels', 'Task bindings', 'Target FPS/task', 'Duration', 'Observed / expected samples', 'Coverage', 'Minimum / average / maximum FPS', 'Maximum sampling gap', 'Disk first → last', 'Result'];
}

function longRunMatrixRows(platforms, observations, reportPrefix = null, targetFpsPerTask = 5) {
  return platforms.map((platform) => {
    const observation = observations.get(platform.id);
    if (!observation) return [platform.name, '—', '—', '—', '—', '—', '—', '—', '—', '—', '—'];
    const label = reportPrefix
      ? link(`${reportPrefix}${platform.id}/dual-cv-72h/report.html`, platform.name)
      : platform.name;
    return [
      label,
      observation.configuredChannels,
      observation.businessTaskBindings,
      targetFpsPerTask,
      '72 h',
      `${observation.samples.observed} / ${observation.samples.expected}`,
      percent(observation.samples.coverageRatio),
      `${observation.fps.minimum} / ${observation.fps.average} / ${observation.fps.maximum}`,
      `${observation.samples.maximumGapSeconds} s`,
      `${percentWhole(observation.diskTrendPercent.first)} → ${percentWhole(observation.diskTrendPercent.last)}`,
      observation.status,
    ];
  });
}

function renderCaseReport(platform, item) {
  const body = `<h1>${escapeHtml(platform.name)} · ${escapeHtml(caseLabel(item))}</h1>` +
    `<p class="lead">${item.configuredChannels} configured channels · ${item.targetFps} FPS · 30 s/step</p>` +
    notice(caseNotice(item), item.boundaryKind === 'lower-bound' ? '' : 'experimental') +
    renderStepTable(item) +
    `<p>${anchor('../../cases.json', 'Open canonical JSON')}</p>`;
  return page(`${platform.name} ${caseLabel(item)}`, individualCaseNav(), body);
}

function renderVlmReport(platform, observation, vlm) {
  const acceptance = vlm.endToEndAcceptance?.platforms?.find((item) => item.platformId === observation.platformId);
  const rows = observation.steps.map((step) => [
    step.channels,
    `${step.holdSeconds} s`,
    step.targetFpsPerChannel,
    step.currentRouteFps,
    `${value(step.minimumActiveRouteFps)} / ${percent(step.minimumActiveRouteFpsRatioObserved)}`,
    percent(step.averageDiscardRate),
    percentWhole(step.acceleratorPeakPercent),
    percentWhole(step.cpuPeakPercent),
    percentWhole(step.memoryPeakPercent),
    status(step.readiness?.status),
    status(step.result),
    value(step.failureReason),
  ]);
  const body = `<h1>${escapeHtml(platform.name)} · Validated VLM performance</h1>` +
    `<p class="lead">Last passing: ${observation.capacityBoundary?.verifiedPassingChannels ?? '—'} channels</p>` +
    notice(renderVlmScope(), 'scope-note') +
    table(['Channels', 'Hold', 'Target FPS/ch', 'Current new-route FPS', 'Minimum active-route FPS / target ratio', 'Avg discard', 'Accelerator', 'CPU', 'Memory', 'New-route readiness', 'Executed gate', 'Failure reason'], rows) +
    `<h2>Minimum end-to-end acceptance</h2>` +
    table(
      ['Model load', 'Task creation', 'Valid inference', 'Event/alarm', 'Task recovery after restart', 'Result'],
      [[status(acceptance?.modelLoad), status(acceptance?.taskCreation), status(acceptance?.validInferenceResult), status(acceptance?.eventOrAlarmOutput), status(acceptance?.taskRecoveryAfterServiceRestart), status(acceptance?.status)]],
    ) +
    `<h2>Frozen identities</h2>` +
    table(
      ['Candidate package SHA-256', 'VLM model SHA-256', 'Tokenizer SHA-256', 'Engine SHA-256', 'End-to-end evidence SHA-256', 'Evidence bytes'],
      [[observation.package?.sha256, observation.modelIdentity?.model?.sha256, observation.modelIdentity?.tokenizer?.sha256, observation.runtimeIdentity?.engineSha256, acceptance?.evidenceSha256, acceptance?.evidenceSizeBytes]],
    ) +
    `<p>Test source: <code>${escapeHtml(vlm.source?.commit ?? '—')}</code> · tree <code>${escapeHtml(vlm.source?.tree ?? '—')}</code> · ` +
    `${anchor('../../vlm-observations.json', 'canonical data')} · ` +
    `${anchor('../../../methodology.md', 'methodology')}</p>`;
  return page(`${platform.name} VLM`, workloadNav(), body);
}

function renderStepTable(item) {
  const mixed = item.workload === 'concurrent-mixed';
  const rows = item.steps.map((step) => {
    const base = [step.channels, `${step.holdSeconds} s`];
    if (mixed) {
      base.push(value(step.tasks.find((task) => task.name === 'person-detector')?.minimumProcessingFps));
      base.push(value(step.tasks.find((task) => task.name === 'no-safety-helmet-analysis')?.minimumProcessingFps));
    } else {
      base.push(value(step.minimumProcessingFps));
    }
    base.push(
      value(step.maximumCriticalPathLatencyMs),
      percent(step.averageDiscardRate),
      percentWhole(step.acceleratorPeakPercent),
      percentWhole(step.cpuPeakPercent),
      percentWhole(step.memoryPeakPercent),
      status(step.result),
      value(step.failureReason),
    );
    return base;
  });
  const headers = mixed
    ? ['Channels', 'Hold', 'Person min FPS', 'Helmet-analysis min FPS', 'Critical path ms', 'Avg discard', 'Accelerator', 'CPU', 'Memory', 'Result', 'Reason']
    : ['Channels', 'Hold', 'Minimum FPS', 'Critical path ms', 'Avg discard', 'Accelerator', 'CPU', 'Memory', 'Result', 'Reason'];
  return table(headers, rows);
}

function page(title, nav, body) {
  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>${escapeHtml(title)}</title>
  <style>${styles()}</style>
</head>
<body><main>${nav}${body}</main></body>
</html>
`;
}

function rootNav() {
  return `<nav class="report-nav" aria-label="Report navigation"><span>AnetVision 1.1</span></nav>`;
}

function platformNav() {
  return `<nav class="report-nav" aria-label="Report navigation">${anchor(`../../report.html`, 'Multi-platform report')}</nav>`;
}

function longRunNav() {
  return `<nav class="report-nav" aria-label="Report navigation">${anchor(`../../report.html`, 'Multi-platform report')}</nav>`;
}

function platformLongRunNav() {
  return `<nav class="report-nav" aria-label="Report navigation">${anchor(`../../../report.html`, 'Multi-platform report')}${anchor(`../report.html`, 'Platform overview')}${anchor(`../../dual-cv-72h/report.html`, '72-hour multi-platform report')}</nav>`;
}

function caseIndexNav() {
  return `<nav class="report-nav" aria-label="Report navigation">${anchor(`../../../report.html`, 'Multi-platform report')}${anchor(`../report.html`, 'Platform overview')}</nav>`;
}

function workloadNav() {
  return `<nav class="report-nav" aria-label="Report navigation">${anchor(`../../../report.html`, 'Multi-platform report')}${anchor(`../report.html`, 'Platform overview')}</nav>`;
}

function individualCaseNav() {
  return `<nav class="report-nav" aria-label="Report navigation">${anchor(`../../../../report.html`, 'Multi-platform report')}${anchor(`../../report.html`, 'Platform overview')}${anchor(`../report.html`, 'Case index')}</nav>`;
}

function table(headers, rows) {
  return `<div class="table" tabindex="0" role="region" aria-label="Scrollable data table"><table><thead><tr>${headers.map((item) => `<th>${escapeHtml(item)}</th>`).join('')}</tr></thead><tbody>${rows.map((row) => `<tr>${row.map((item) => `<td${statusAttribute(item)}>${renderCell(item)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
}

function statusAttribute(item) {
  return item === 'PASS' ? ' data-status="PASS"' : item === 'STOP' || item === 'FAIL' ? ' data-status="FAIL"' : '';
}

function renderCell(item) {
  if (item && typeof item === 'object' && item.__html) return item.__html;
  return escapeHtml(value(item));
}

function link(href, text) {
  return { __html: anchor(href, text) };
}

function anchor(href, text) {
  return `<a href="${escapeHtml(href)}">${escapeHtml(text)}</a>`;
}

function notice(text, extraClass = '') {
  return `<p class="notice${extraClass ? ` ${extraClass}` : ''}">${escapeHtml(text)}</p>`;
}

function findCase(platform, workload, fps) {
  return selectPreferredCase(platform.cases.filter((item) => item.workload === workload && item.targetFps === fps));
}

function findWorkloadCase(platform, workload) {
  return selectPreferredCase(platform.cases.filter((item) => item.workload === workload));
}

function selectPreferredCase(cases) {
  return cases.reduce((selected, item) => (
      !selected || item.configuredChannels > selected.configuredChannels ? item : selected
  ), null);
}

function matrixEntry(value) {
  return {
    caseId: value.caseId,
    workload: value.workload,
    targetFps: value.targetFps,
    configuredChannels: value.configuredChannels,
    outcome: value.outcome,
    boundaryKind: value.boundaryKind,
    lastPassingChannels: value.lastPassingChannels,
    firstBlockedChannels: value.firstBlockedChannels,
    display: displayBoundary(value),
    blockedReason: value.blockedReason,
  };
}

function displayBoundary(item) {
  if (!item) return '—';
  if (item.boundaryKind === 'lower-bound') return `≥${item.lastPassingChannels}`;
  if (item.boundaryKind === 'binding-blocked') return `≥${item.lastPassingChannels}*`;
  if (item.boundaryKind === 'storage-blocked') return `≥${item.lastPassingChannels}†`;
  return String(item.lastPassingChannels);
}

function boundaryLegend() {
  return 'Values are last-passing channels; ≥ means the configured maximum still passed, * means the next binding was blocked, and † means expansion was blocked before measurement by storage preconditions.';
}

function platformLabel(platform) {
  return platform.scope === 'release-platform' ? platform.name : `${platform.name} (experimental)`;
}

function workloadLabel(workload) {
  if (workload === 'person-detector') return 'Person detector';
  if (workload === 'no-safety-helmet-analysis') return 'No-safety-helmet analysis';
  if (workload === 'concurrent-mixed') return 'Concurrent mixed workload';
  return workload;
}

function capacityBoundaryReason(observation) {
  const boundary = observation?.capacityBoundary;
  const step = observation?.steps?.find((item) => item.channels === boundary?.firstFailureChannels);
  if (boundary?.firstFailureCategory === 'fps-ratio') return `${step?.channels ?? 'Next'} channels: minimum active-route FPS ratio ${percent(step?.minimumActiveRouteFpsRatioObserved)}, below the 80% gate`;
  return value(step?.failureReason ?? boundary?.firstFailureCategory);
}

function caseLabel(item) {
  return `${workloadLabel(item.workload)} ${item.targetFps} FPS × ${item.configuredChannels}`;
}

function boundaryKindLabel(kind) {
  const labels = {
    'lower-bound': 'lower bound',
    'binding-blocked': 'binding blocked',
    'storage-blocked': 'storage blocked',
    'performance-stop': 'performance stop',
  };
  return labels[kind] ?? kind;
}

function caseNotice(item) {
  if (item.boundaryKind === 'lower-bound') return `All ${item.configuredChannels} configured channels passed; this is an observed lower bound, not a maximum or recommendation.`;
  if (item.boundaryKind === 'binding-blocked') return `${item.lastPassingChannels} channels completed measurement; channel ${item.firstBlockedChannels} was blocked during binding.`;
  if (item.boundaryKind === 'storage-blocked') return `${item.lastPassingChannels} channels completed measurement; further expansion was blocked before measurement by storage preconditions.`;
  return `Last passing point: ${item.lastPassingChannels} channels; ${item.blockedReason ?? 'the following step triggered a performance stop'}.`;
}

function value(input) {
  return input === null || input === undefined || input === '' ? '—' : String(input);
}

function percent(input) {
  return input === null || input === undefined ? '—' : `${Number((input * 100).toFixed(2))}%`;
}

function percentWhole(input) {
  return input === null || input === undefined ? '—' : `${input}%`;
}

function status(input) {
  if (input === null || input === undefined) return '—';
  return String(input);
}

function escapeHtml(input) {
  return value(input).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
}

function styles() {
  return ':root{color-scheme:light}*{box-sizing:border-box}body{margin:0;background:#f7f9fc;color:#172033;font:15px/1.65,Inter,"Segoe UI",Arial,sans-serif}main{max-width:1120px;margin:auto;padding:42px 24px 70px;min-width:0}h1{font-size:32px;line-height:1.25;margin:0 0 8px;letter-spacing:-.02em}h2{margin-top:38px;line-height:1.35}h3{margin-top:28px}.lead{color:#526071}.notice{background:#eef4ff;border-left:4px solid #2563eb;padding:14px 16px;border-radius:0 8px 8px 0}.experimental{background:#fff7e8;border-left-color:#d97706}.evidence-notes{margin:28px 0;padding:12px 16px;border:1px solid #dce3ed;border-radius:8px;background:#fff}.evidence-notes summary{cursor:pointer;font-weight:700}.report-nav{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:0 0 22px}.report-nav a,.report-nav span{display:inline-flex;align-items:center;min-height:34px;padding:5px 11px;border:1px solid #cbd5e1;border-radius:999px;background:#fff;color:#1d4ed8;text-decoration:none}.report-nav span{color:#475569;background:#f8fafc}.table{max-width:100%;overflow-x:auto;overscroll-behavior-inline:contain;-webkit-overflow-scrolling:touch;border:1px solid #dce3ed;border-radius:8px;margin:12px 0 24px;background:#fff}.table:focus{outline:2px solid #93c5fd;outline-offset:2px}table{border-collapse:collapse;width:100%;background:#fff}th,td{padding:10px 12px;border-bottom:1px solid #dce3ed;text-align:left;vertical-align:top}th{background:#f1f5f9;white-space:nowrap}tr:last-child td{border-bottom:0}td[data-status="PASS"]{color:#047857;font-weight:700}td[data-status="FAIL"]{color:#b91c1c;font-weight:700}img{display:block;max-width:100%;height:auto;margin:24px auto;background:#fff;border:1px solid #e2e8f0;border-radius:10px}code{background:#eef2f7;padding:2px 5px;border-radius:4px;overflow-wrap:anywhere;word-break:break-word}a{color:#1d4ed8}@media(max-width:600px){main{padding:26px 15px 52px}h1{font-size:27px}h2{font-size:22px;margin-top:32px}.table{margin-right:0}.table table{width:max-content;min-width:100%;max-width:none}th,td{padding:9px 11px;min-width:76px}img{margin:18px auto}.report-nav{gap:7px}.report-nav a,.report-nav span{font-size:13px;min-height:32px;padding:4px 9px}}';
}

function copyCanonicalAssets(sourceRoot, outputRoot, platformIds) {
  const canonicalCaseFiles = new Set(platformIds.map((id) => `results/${id}/cases.json`));
  for (const file of walk(sourceRoot)) {
    const relative = path.relative(sourceRoot, file).replaceAll('\\', '/');
    if (!canonicalStaticAsset(relative, canonicalCaseFiles)) continue;
    const target = path.join(outputRoot, ...relative.split('/'));
    fs.mkdirSync(path.dirname(target), { recursive: true });
    fs.copyFileSync(file, target);
  }
}

function canonicalStaticAsset(relative, canonicalCaseFiles) {
  if (relative === 'SHA256SUMS' || /^report\.html$/.test(relative)) return false;
  if (!relative.startsWith('results/')) return true;
  return canonicalCaseFiles.has(relative)
    || relative === 'results/cases.schema.json'
    || relative === 'results/vlm-observations.json'
    || relative === 'results/dual-cv-72h.json';
}

function removeGeneratedPages(outputRoot, platformIds) {
  for (const relative of [
    'report.html',
    'results/cases.json',
    'results/index.json',
    'results/workload-matrix.json',
    'results/dual-cv-72h',
  ]) {
    removePath(path.join(outputRoot, ...relative.split('/')));
  }
  for (const platform of platformIds) {
    for (const relative of [
      `results/${platform}/report.html`,
      `results/${platform}/command.txt`,
      `results/${platform}/environment.json`,
      `results/${platform}/metrics.json`,
      `results/${platform}/summary.json`,
      `results/${platform}/test.log`,
      `results/${platform}/cases`,
      `results/${platform}/single-detector`,
      `results/${platform}/dual-detector`,
      `results/${platform}/single-workload`,
      `results/${platform}/concurrent-mixed`,
      `results/${platform}/dual-cv-72h`,
      `results/${platform}/vlm-observation`,
    ]) removePath(path.join(outputRoot, ...relative.split('/')));
  }
  removePath(path.join(outputRoot, 'SHA256SUMS'));
}

function removePath(target) {
  if (!fs.existsSync(target)) return;
  fs.rmSync(target, { recursive: true, force: false });
}

function writeReport(outputRoot, relative, html) {
  const file = path.join(outputRoot, ...relative.split('/'));
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, html, 'utf8');
}

export function writeChecksums(outputRoot) {
  const checksumPath = path.join(outputRoot, 'SHA256SUMS');
  const lines = walk(outputRoot)
    .filter((file) => path.resolve(file) !== path.resolve(checksumPath))
    .map((file) => {
      const relative = path.relative(outputRoot, file).replaceAll('\\', '/');
      const digest = crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
      return `${digest}  ${relative}`;
    })
    .sort();
  fs.writeFileSync(checksumPath, `${lines.join('\n')}\n`, 'utf8');
}

function writeJson(file, value) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, `${JSON.stringify(value, null, 2)}\n`, 'utf8');
}

function readJson(file) {
  return JSON.parse(fs.readFileSync(file, 'utf8'));
}

function walk(directory) {
  if (!fs.existsSync(directory)) return [];
  return fs.readdirSync(directory, { withFileTypes: true }).flatMap((entry) => {
    const full = path.join(directory, entry.name);
    return entry.isDirectory() ? walk(full) : [full];
  });
}

function parseArgs(args) {
  const options = {};
  for (let index = 0; index < args.length; index += 1) {
    const argument = args[index];
    if (argument === '--source') options.sourceRoot = requireValue(args, ++index, argument);
    else if (argument === '--output') options.outputRoot = requireValue(args, ++index, argument);
    else if (argument === '--write-source-checksums') options.writeSourceChecksums = true;
    else throw new Error(`unknown argument: ${argument}`);
  }
  return options;
}

function requireValue(args, index, option) {
  if (!args[index]) throw new Error(`${option} requires a value`);
  return args[index];
}
