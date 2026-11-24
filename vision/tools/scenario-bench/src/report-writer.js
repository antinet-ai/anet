// Emit metrics.json, summary.json, and a self-contained HTML report.

import fs from 'node:fs';
import path from 'node:path';
import { summarizeStep } from './step-evaluator.js';
import {
  resolveTaskThresholds,
  strategyForTask,
  strategyForTaskType,
  thresholdLabel,
} from './task-strategies.js';

export class ReportWriter {
  constructor(outputDir, { partialWriteIntervalMs = 30_000, now = () => Date.now() } = {}) {
    this.outputDir = path.resolve(outputDir);
    this.partialWriteIntervalMs = partialWriteIntervalMs;
    this.now = now;
    this.lastPartialWriteAt = null;
  }

  async write(runResult) {
    fs.mkdirSync(this.outputDir, { recursive: true });

    const jsonPath = path.join(this.outputDir, 'metrics.json');
    fs.writeFileSync(jsonPath, JSON.stringify(runResult, null, 2), 'utf8');

    const stepSummaries = this._summarizeSteps(runResult);
    const summary = this._buildSummary(runResult, stepSummaries);
    const summaryPath = path.join(this.outputDir, 'summary.json');
    fs.writeFileSync(summaryPath, JSON.stringify(summary, null, 2), 'utf8');

    const html = this._renderHtml(runResult, stepSummaries, summary);
    const htmlPath = path.join(this.outputDir, 'report.html');
    fs.writeFileSync(htmlPath, html, 'utf8');

    return { jsonPath, summaryPath, htmlPath };
  }

  async writePartial(runResult, { force = false } = {}) {
    const now = this.now();
    if (!force && this.lastPartialWriteAt != null
        && now - this.lastPartialWriteAt < this.partialWriteIntervalMs) {
      return { jsonPath: null, skipped: true };
    }
    fs.mkdirSync(this.outputDir, { recursive: true });
    const jsonPath = path.join(this.outputDir, 'metrics.partial.json');
    const temporaryPath = `${jsonPath}.tmp`;
    fs.writeFileSync(temporaryPath, JSON.stringify(runResult, null, 2), 'utf8');
    fs.renameSync(temporaryPath, jsonPath);
    this.lastPartialWriteAt = now;
    return { jsonPath, skipped: false };
  }

  _summarizeSteps(r) {
    const samples = r.samples ?? [];
    const thresholds = r.thresholds ?? {};
    const videoMode = r.videoMode ?? 'local';
    const sampleIntervalSec = resolveSampleIntervalSec(r, samples);
    return buildReportSteps(r).map((st) => {
      const summary = this._summarizeStep(st, samples, thresholds, videoMode);
      return {
        ...summary,
        holdWindow: evaluateHoldWindow(st, samples, sampleIntervalSec),
      };
    });
  }

  _summarizeStep(step, samples, thresholds, videoMode) {
    return summarizeStep(step, samples, thresholds, videoMode);
  }

  _buildSummary(r, stepSummaries) {
    const ran = stepSummaries.filter((s) => !s.skipped);
    const qualifiedRan = ran
      .filter((s) => s.qualified !== false)
      .sort((a, b) => a.channels - b.channels);
    const qualifiedWithEvidence = qualifiedRan.map((summary) => ({
      ...summary,
      executionEvidence: assessStepExecutionEvidence(r, summary),
    }));
    const firstFailed = qualifiedWithEvidence.find((s) => s.pass === false) ?? null;
    const runtimeBottleneck = normalizeBottleneck(r.bottleneck, stepSummaries);
    // A report-time FAIL is not evidence that the runner stopped. Keep the raw
    // runtime bottleneck separate instead of synthesizing one from a summary.
    const bottleneck = runtimeBottleneck;
    const hasBottleneck = Boolean(bottleneck);
    const configuredVerifiedPassed = qualifiedWithEvidence.filter((s) =>
      s.pass && s.executionEvidence.complete
        && (!hasBottleneck || s.step.index < bottleneck.stepIndex),
    );
    const maxConfiguredVerifiedPassedChannels = configuredVerifiedPassed.length
      ? Math.max(...configuredVerifiedPassed.map((s) => s.channels))
      : null;
    const passingPrefix = continuousPassingPrefix(qualifiedWithEvidence);
    const maxContiguousPassedChannels = passingPrefix.length
      ? passingPrefix[passingPrefix.length - 1].channels
      : null;
    const continuousProfile = isContinuousChannelProfile(qualifiedWithEvidence);
    const capacityProfile = r.profileMode === 'capacity' || continuousProfile;
    const maxVerifiedPassedChannels = capacityProfile
      ? maxContiguousPassedChannels
      : maxConfiguredVerifiedPassedChannels;
    const vlmThroughputGateDisabled = (r.tasks ?? []).some((task) => {
      if (strategyForTask(task).id !== 'vlm') return false;
      const rules = resolveTaskThresholds(r.thresholds ?? {}, task);
      return rules.minFpsRatio == null && rules.minThroughputFps == null;
    });
    const capacityEligible = !vlmThroughputGateDisabled;
    const allRanStepsPass = qualifiedWithEvidence.length > 0
      && qualifiedWithEvidence.every((s) => s.pass);
    const nextPrefixChannel = (maxContiguousPassedChannels ?? 0) + 1;
    const capacityFailure = r.status !== 'aborted' && capacityProfile
      ? qualifiedWithEvidence.find((s) =>
          s.channels === nextPrefixChannel && s.pass === false) ?? null
      : null;
    const executionIssues = [];
    for (const summary of qualifiedWithEvidence) {
      executionIssues.push(...summary.executionEvidence.issues.map(
        (issue) => `${summary.channels}ch:${issue}`,
      ));
    }
    if (r.status === 'aborted') executionIssues.push('device-execution-aborted');

    const rawRuntimeBottleneck = r.bottleneck ?? null;
    const rawRuntimeIsThreshold = isRuntimeThresholdBottleneck(rawRuntimeBottleneck);
    if (rawRuntimeBottleneck && !rawRuntimeIsThreshold) {
      executionIssues.push(`runtime-stop:${rawRuntimeBottleneck.source ?? 'non-threshold'}`);
    }
    if (firstFailed && !rawRuntimeBottleneck) {
      executionIssues.push('report-failure-without-runtime-bottleneck');
    }
    const runtimeMatchesFirstFailure = firstFailed != null
      && runtimeBottleneckMatchesFailure(rawRuntimeBottleneck, firstFailed);
    if (firstFailed && rawRuntimeBottleneck && !runtimeMatchesFirstFailure) {
      executionIssues.push('runtime-bottleneck-does-not-match-first-failure');
    }
    if (rawRuntimeBottleneck && !firstFailed) {
      executionIssues.push('runtime-bottleneck-without-report-failure');
    }
    if (firstFailed && qualifiedWithEvidence.some((s) => s.channels > firstFailed.channels)) {
      executionIssues.push('steps-executed-after-first-failure');
    }
    const capacityExecutionBlocked = executionIssues.length > 0;
    const overallPass = r.status !== 'aborted'
      && allRanStepsPass
      && !hasBottleneck
      && !capacityExecutionBlocked;
    const configuredUpperChannels = maxConfiguredChannels(r);
    const observedUpperChannels = qualifiedWithEvidence.length
      ? qualifiedWithEvidence[qualifiedWithEvidence.length - 1].channels
      : null;
    const reachedConfiguredUpper = configuredUpperChannels == null
      || observedUpperChannels === configuredUpperChannels;
    const maxStableChannelsExact = capacityEligible
      && capacityProfile
      && !capacityExecutionBlocked
      && maxContiguousPassedChannels != null
      && capacityFailure != null
      && capacityFailure.executionEvidence.complete
      && runtimeBottleneckMatchesFailure(rawRuntimeBottleneck, capacityFailure);
    const capacityLowerBound = capacityEligible
      && capacityProfile
      && !capacityExecutionBlocked
      && overallPass
      && continuousProfile
      && reachedConfiguredUpper
      && maxContiguousPassedChannels != null;
    const capacityMeasured = maxStableChannelsExact || capacityLowerBound;
    const maxStableChannels = capacityMeasured ? maxContiguousPassedChannels : null;
    const capacityExclusionReason = vlmThroughputGateDisabled
      ? 'vlm-throughput-gate-disabled'
      : capacityExecutionBlocked
        ? 'execution-blocked'
        : capacityProfile && maxContiguousPassedChannels == null
          ? 'no-contiguous-passing-prefix'
          : capacityProfile && !capacityMeasured
            ? 'incomplete-contiguous-scan'
            : null;
    const prefixEvidence = maxContiguousPassedChannels == null
      ? 'No contiguous passing prefix starting from 1 channel'
      : `Verified contiguous passes from 1 to ${maxContiguousPassedChannels} channels`;
    const blockedStepNumber = bottleneck?.stepNumber
      ?? (firstFailed ? firstFailed.step.index + 1 : '?');
    const blockedChannels = bottleneck?.channels ?? firstFailed?.channels ?? '?';
    const blockedReason = (bottleneck?.reason
      ?? firstFailed?.reasons?.join('; ')
      ?? executionIssues.join('; ')) || 'Device execution did not complete';

    let conclusion;
    if (r.status === 'aborted') {
      conclusion = `Load test interrupted: stopped at ${r.error?.atChannels ?? '?'} channels, reason: ${r.error?.message ?? 'unknown error'}; ${prefixEvidence}. An interruption does not count as a capacity failure; no capacity conclusion for this run`;
    } else if (vlmThroughputGateDisabled) {
      const stopText = bottleneck
        ? `; stopped at step ${bottleneck.stepNumber} (${bottleneck.channels} channels), reason: ${bottleneck.reason}`
        : '';
      conclusion = `VLM FPS gate disabled; completed short non-FPS observations up to ${maxVerifiedPassedChannels ?? 0} channels; no capacity conclusion${stopText}`;
    } else if (maxStableChannelsExact) {
      conclusion = `Capacity limit: ${maxStableChannels} channels; step ${capacityFailure.step.index + 1} (${capacityFailure.channels} channels) failed the capacity gate, reason: ${capacityFailure.reasons.join('; ')}`;
    } else if (capacityLowerBound) {
      conclusion = `All configured channel counts passed; capacity lower bound: ≥${maxStableChannels} channels (reached the configured maximum; no failure boundary measured)`;
    } else if (capacityExecutionBlocked) {
      conclusion = `Load test execution blocked: step ${blockedStepNumber} (${blockedChannels} channels), reason: ${blockedReason}; ${prefixEvidence}. The block does not count as a capacity failure; no capacity limit for this run`;
    } else if (capacityProfile && maxContiguousPassedChannels == null) {
      const failureText = firstFailed
        ? `; first failing step is ${firstFailed.channels} channels, reason: ${firstFailed.reasons.join('; ')}`
        : '';
      conclusion = `No contiguous passing prefix starting from 1 channel; no capacity value reported${failureText}`;
    } else if (capacityProfile && firstFailed) {
      conclusion = `${prefixEvidence}; step ${firstFailed.step.index + 1} (${firstFailed.channels} channels) failed, but there is no adjacent contiguous capacity boundary; no exact capacity reported`;
    } else if (bottleneck) {
      const upper = firstFailed?.channels ?? bottleneck.channels;
      conclusion = `Verified passing step: ${maxVerifiedPassedChannels ?? 0} channels; contiguous max stable channels not measured exactly, known >= ${maxVerifiedPassedChannels ?? 0} and < ${upper} channels; step ${bottleneck.stepNumber} at ${bottleneck.channels} channels triggered failure/stop, reason: ${bottleneck.reason}`;
    } else if (overallPass) {
      conclusion = capacityProfile
        ? `${prefixEvidence}, but the contiguous scan did not reach the configured maximum; no capacity conclusion`
        : `All configured steps passed; verified passing step: ${maxVerifiedPassedChannels ?? '-'} channels; contiguous max stable channels not measured exactly`;
    } else {
      conclusion = 'Not enough valid samples to reach a conclusion';
    }

    return {
      scenarioName: r.scenarioName,
      algorithmId: r.algorithmId,
      algorithmName: r.algorithmName,
      tasks: r.tasks ?? [],
      targetFps: r.targetFps,
      videoMode: r.videoMode,
      previewProfile: r.previewProfile ?? { mode: 'none' },
      profileMode: r.profileMode ?? 'configured',
      status: r.status,
      overallPass,
      allRanStepsPass,
      hasBottleneck,
      capacityMeasured,
      capacityExclusionReason,
      capacityExecutionBlocked,
      capacityExecutionIssues: [...new Set(executionIssues)],
      conclusion,
      maxStableChannels,
      maxStableChannelsExact,
      maxVerifiedPassedChannels,
      firstFailedStep: firstFailed ? {
        stepIndex: firstFailed.step.index,
        stepNumber: firstFailed.step.index + 1,
        channels: firstFailed.channels,
        reasons: firstFailed.reasons,
      } : null,
      capacityBound: capacityEligible && !capacityProfile && firstFailed ? {
        lowerInclusive: maxVerifiedPassedChannels,
        upperExclusive: firstFailed.channels,
      } : null,
      bottleneck,
      baselineFps: reportBaselineFps(r, stepSummaries),
      baselineByTask: r.baselineByTask ?? {},
      device: r.device,
      startedAt: r.startedAt,
      endedAt: r.endedAt,
      sampleCount: (r.samples ?? []).length,
      rampProbeChannels: ran.filter((s) => s.qualified === false).map((s) => s.channels),
      holdWindows: qualifiedWithEvidence.map((step) => ({
        channels: step.channels,
        ...step.executionEvidence.holdWindow,
      })),
      vlmReadiness: (r.steps ?? [])
        .filter((step) => step.vlmReadiness)
        .map((step) => step.vlmReadiness),
      mediaStages: stepSummaries.map((step) => ({ channels: step.channels, ...step.mediaStages })),
    };
  }

  _renderHtml(r, stepSummaries, summary) {
    const isVlmReport = (r.tasks ?? []).some((task) => strategyForTask(task).id === 'vlm');
    const throughputHeader = isVlmReport ? 'Newly added channel processing FPS' : 'Processing FPS (reference)';
    const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
    const pass = r.thresholds?.pass ?? {};
    const sampleInterval = estimateSampleIntervalSec(r.samples ?? []);
    const aggregationWindowText = isVlmReport
      ? 'VLM throughput is judged over the full hold window after readiness completes; device resource peaks use the second half of the hold window.'
      : 'Step summaries use the samples from the second half of each step as the stable window.';
    const samplingText = Number.isFinite(sampleInterval)
      ? `Sampled about every ${Math.round(sampleInterval)}s; ${aggregationWindowText}`
      : aggregationWindowText;
    const profileText = summary.capacityExclusionReason === 'vlm-throughput-gate-disabled'
      ? 'VLM throughput gate disabled; this report keeps only short non-FPS observations and measured FPS, and gives no capacity limit.'
      : summary.maxStableChannelsExact
        ? 'This run scans contiguous channel counts, so a capacity limit can be given directly. The capacity limit is the last channel count that ran completely and passed the report thresholds.'
        : summary.capacityMeasured && summary.maxStableChannels != null
          ? `The contiguous scan reached the configured maximum and every channel count passed; this run only establishes a capacity lower bound of ≥${summary.maxStableChannels} channels, not an exact limit.`
          : summary.capacityExecutionBlocked
            ? 'Readiness, task binding or device execution blocks are not capacity failures; this run keeps only the verification evidence for completed channel counts and gives no capacity limit.'
            : summary.capacityExclusionReason === 'no-contiguous-passing-prefix'
              ? 'No contiguous passing prefix starting from 1 channel; no capacity value reported.'
              : `The current steps do not form a complete contiguous capacity boundary, so only verified passing steps are given; instantaneous ramp samples are marked PROBE and do not count toward stable capacity.${summary.capacityBound ? ` Known for this run: >= ${summary.capacityBound.lowerInclusive ?? 0} and < ${summary.capacityBound.upperExclusive} channels.` : ''}`;
    const interpretationRows = [
      ['Capacity conclusion', profileText],
      ['Channel PASS/FAIL', `Each task picks its evaluation strategy by task type. CV uses the critical path, detection node and discard rate by default; VLM uses the analysis FPS attainment rate and sample missing rate by default, with optional end-to-end latency. The global average discard rate threshold is ${pass.avgDiscardRate ?? pass.maxDiscardRate ?? '-'}.`],
      ['Bottleneck stop', 'Runtime protection fuse that stops adding load to the device. CV trips when stable-window FPS falls to half the baseline; VLM uses the target FPS attainment rate so low-frame-rate tasks are not misjudged on a short window. Discard rate, CPU and memory protections apply to both.'],
      ['Sampling window', samplingText],
      ['Failure reasons', 'Failure reasons in the tables come from the failed threshold items; if a bottleneck stop also occurred, the banner at the top shows the runtime reason that triggered the early stop.'],
    ];
    const baseRows = [
      ['Scenario', r.scenarioName],
      ['Tasks', formatTaskList(r.tasks, r.algorithmId, r.algorithmName)],
      ['Task strategies', formatTaskStrategies(r.tasks)],
      ['Configured FPS (reference)', formatTargetFps(r.tasks, r.targetFps)],
      ['Video mode', r.videoMode],
      ['Preview load', formatPreviewProfile(r.previewProfile)],
      ['Device', `${r.device?.model ?? ''} / ${r.device?.sn ?? ''}`],
      ['Software version', r.device?.softwareVersion ?? ''],
      ['Start time', r.startedAt],
      ['End time', r.endedAt],
      ['Total samples', (r.samples ?? []).length],
      ['Baseline FPS (reference)', summary.baselineFps != null ? `${summary.baselineFps} (step 1, 1ch)` : '-'],
    ];

    const bottleneckBanner = summary.bottleneck
      ? `<div class="banner warn"><strong>${summary.capacityExecutionBlocked ? 'Execution blocked (not a capacity failure)' : 'Bottleneck detected'}</strong><br>Step ${summary.bottleneck.stepNumber} (${summary.bottleneck.channels} channels${summary.bottleneck.targetChannels && summary.bottleneck.targetChannels !== summary.bottleneck.channels ? `, target ${summary.bottleneck.targetChannels} channels` : ''}) triggered a stop. Reason: ${esc(summary.bottleneck.reason)}</div>`
      : '';

    const abortedBanner = r.status === 'aborted'
      ? `<div class="banner error"><strong>Load test interrupted (partial report)</strong><br>Interrupted at ${r.error?.atChannels ?? '?'} channels / step ${r.error?.atStepIndex != null ? r.error.atStepIndex + 1 : '?'}. Reason: ${esc(r.error?.message ?? 'unknown error')}</div>`
      : '';

    const runBadge = summary.hasBottleneck
      ? { className: 'warn', label: 'STOPPED' }
      : (summary.overallPass ? { className: 'pass', label: 'PASS' } : { className: 'fail', label: 'FAIL' });
    const stepStatus = (s) => {
      if (s.skipped) return { className: 'na', label: 'SKIP' };
      if (summary.bottleneck?.stepIndex === s.step.index
          && (summary.bottleneck.channels == null || summary.bottleneck.channels === s.channels)) {
        return { className: 'warn', label: 'STOPPED' };
      }
      if (s.qualified === false) return { className: 'na', label: 'PROBE' };
      return s.pass ? { className: 'pass', label: 'PASS' } : { className: 'fail', label: 'FAIL' };
    };

    const stepRows = stepSummaries.map((s, rowIndex) => {
      const status = stepStatus(s);
      const displayedFps = isVlmReport ? (s.currentRouteFps ?? s.minFpsAcross) : s.minFpsAcross;
      return `
      <tr>
        <td>${rowIndex + 1}</td>
        <td>${s.channels}</td>
        <td>${s.holdSec}s</td>
        <td>${s.targetFps ?? '-'}</td>
        <td>${displayedFps ?? '-'}</td>
        <td>${s.criticalPathLatencyMs ?? '-'}</td>
        <td>${s.detectorLatencyMs ?? '-'}</td>
        <td>${s.avgDiscard != null ? s.avgDiscard : '-'}</td>
        <td>${s.maxDiscard != null ? s.maxDiscard : '-'}</td>
        <td class="${s.maxNpu >= 90 ? 'fail' : ''}">${s.maxNpu != null ? s.maxNpu + '%' : '-'}</td>
        <td class="${s.maxAcceleratorMem >= 90 ? 'fail' : ''}">${s.maxAcceleratorMem != null ? s.maxAcceleratorMem + '%' : '-'}</td>
        <td class="${s.maxCpu >= 90 ? 'fail' : ''}">${s.maxCpu != null ? s.maxCpu + '%' : '-'}</td>
        <td class="${s.maxMem >= 90 ? 'fail' : ''}">${s.maxMem != null ? s.maxMem + '%' : '-'}</td>
        <td class="${s.maxDiskUsedPercent >= 90 ? 'fail' : ''}">${s.maxDiskUsedPercent != null ? s.maxDiskUsedPercent + '%' : '-'}</td>
        <td>${formatMib(s.maxPoolInUseBytes)}/${formatMib(s.maxPoolAllocatedBytes)}/${s.maxPoolUtilizationPercent != null ? s.maxPoolUtilizationPercent + '%' : '-'}</td>
        <td class="${status.className}">${status.label}</td>
        <td>${esc((s.reasons ?? []).join('; '))}</td>
      </tr>`;
    }).join('');

    const verdictRows = stepSummaries.flatMap((s) =>
      s.perThreshold.map((t) => `
        <tr>
          <td>${s.channels}ch</td>
          <td>${esc(t.taskDisplayName ?? t.taskKey ?? '-')}</td>
          <td>${esc(t.strategy ?? '-')}</td>
          <td>${esc(thresholdLabel(t.name, strategyForTask(t)))}</td>
          <td>${t.threshold ?? '-'}</td>
          <td>${t.actual ?? '-'}</td>
          <td class="${t.result === 'PASS' ? 'pass' : (t.result === 'FAIL' ? 'fail' : 'na')}">${t.result}</td>
        </tr>`),
    ).join('');

    const taskRows = stepSummaries.flatMap((s) =>
      (s.taskStats ?? []).map((t) => `
        <tr>
          <td>${s.channels}ch</td>
          <td>${esc(t.taskDisplayName ?? t.taskKey)}</td>
          <td>${esc(t.strategy)}</td>
          <td>${t.algorithmId ?? '-'}</td>
          <td>${t.bindingCount}</td>
          <td>${t.minThroughputFps ?? '-'}</td>
          <td>${t.minFpsRatio != null ? formatPercent(t.minFpsRatio) : '-'}</td>
          <td>${t.maxMissingRate != null ? formatPercent(t.maxMissingRate) : '-'}</td>
          <td>${t.avgDiscardRate ?? '-'}</td>
          <td>${t.maxPrimaryLatencyMs ?? '-'}</td>
          <td>${t.maxCriticalPathLatencyMs ?? '-'}</td>
        </tr>`),
    ).join('');

    const mediaRows = stepSummaries.map((s) => {
      const m = s.mediaStages ?? {};
      return `<tr>
        <td>${s.channels}ch</td>
        <td>${metric(m.preprocessAvgMs)}</td>
        <td>${metric(m.inferAvgMs)}</td>
        <td>${metric(m.postprocessAvgMs)}</td>
        <td>${metric(m.colorConvertAvgMs)}/${metric(m.blobConvertAvgMs)}</td>
        <td>${metric(m.graphForwardAvgMs)}/${metric(m.resultParseAvgMs)}</td>
        <td>${metric(m.rknnPrepareAvgMs)}/${metric(m.rknnInputsSetAvgMs)}</td>
        <td>${metric(m.rknnRunAvgMs)}/${metric(m.rknnOutputsGetAvgMs)}/${metric(m.rknnOutputsReleaseAvgMs)}/${metric(m.rknnOutputTransformAvgMs)}</td>
        <td>${metric(m.rknnForwardAvgMs)}/${m.rknnForwardFailures ?? '-'}</td>
        <td>${metric(m.rknnDetectorForwardAvgMs)}/${metric(m.rknnDetectorMutexWaitAvgMs)}/${m.rknnDetectorForwardFailures ?? '-'}</td>
        <td>${metric(m.rknnRgaFillAvgMs)}/${metric(m.rknnRgaResizeColorAvgMs)}/${metric(m.rknnRgaCropResizeAvgMs)}/${m.rknnRgaCropResizeCalls ?? '-'}/${m.rknnRgaCropDmaBufFrames ?? '-'}/${m.rknnRgaCropHostFallbacks ?? '-'}/${metric(m.rknnNativeInputMapAvgMs)}/${m.rknnPreprocessFastHits ?? '-'}/${m.rknnRgaFailures ?? '-'}/${m.rknnRgaCropResizeFailures ?? '-'}</td>
        <td>${m.rknnCpuResizeFallbacks ?? '-'}/${m.rknnCpuCropResizeFallbacks ?? '-'}/${m.rknnCpuNormalizeFallbacks ?? '-'}/${m.rknnInputCompatibilityFallbacks ?? '-'}</td>
        <td>${m.rknnBoundInputBindAttempts ?? '-'}/${m.rknnBoundInputBindFailures ?? '-'}/${m.rknnBoundInputFrames ?? '-'}/${metric(m.rknnBoundInputCopyAvgMs)}/${metric(m.rknnBoundInputSyncAvgMs)}/${formatMib(m.rknnBoundInputCopyAvgBytes)}/${m.rknnBoundInputCopyFailures ?? '-'}/${m.rknnBoundInputSyncFailures ?? '-'}</td>
        <td>${m.rknnRgaBoundInputBindAttempts ?? '-'}/${m.rknnRgaBoundInputBindFailures ?? '-'}/${m.rknnRgaBoundInputImportCalls ?? '-'}/${metric(m.rknnRgaBoundInputImportAvgMs)}/${m.rknnRgaBoundInputImportFailures ?? '-'}/${m.rknnRgaBoundInputFrames ?? '-'}/${m.rknnRgaBoundUint8Frames ?? '-'}/${m.rknnRgaBoundNativeInt8Frames ?? '-'}/${m.rknnRgaBoundRequantizeCalls ?? '-'}/${metric(m.rknnRgaBoundRequantizeAvgMs)}/${m.rknnRgaBoundRequantizeFailures ?? '-'}/${m.rknnRgaBoundInputNormalizeBypasses ?? '-'}</td>
        <td>${m.rknnMppDmaBufImportCalls ?? '-'}/${metric(m.rknnMppDmaBufImportAvgMs)}/${m.rknnMppDmaBufImportFailures ?? '-'}/${m.rknnMppDmaBufFrames ?? '-'}/${m.rknnMppDmaBufFallbacks ?? '-'}/${formatMib(m.rknnMppDmaBufSourceAvgBytes)}</td>
        <td>${m.rknnNativeInt8Outputs ?? '-'}/${m.rknnFloatOutputs ?? '-'}/${m.rknnOutputCompatibilityFallbacks ?? '-'}/${formatMib(m.rknnNativeOutputAvgBytes)}/${formatMib(m.rknnFloatOutputAvgBytes)}</td>
        <td>${metric(m.rknnYolov8DflAvgMs)}/${metric(m.rknnYolov8ClassAvgMs)}</td>
        <td>${m.rknnYolov8DirectCandidateCalls ?? '-'}/${m.rknnYolov8DirectCandidateFailures ?? '-'}/${metric(m.rknnYolov8DirectAvgPointsScanned)}/${metric(m.rknnYolov8DirectAvgPointsDecoded)}/${metric(m.rknnYolov8ScoreSumAvgPointsRejected)}/${formatMib(m.rknnYolov8LogicalFloatBytesAvoided)}</td>
        <td>${metric(m.yolov8PostprocessAvgMs)}/${metric(m.yolov8NmsAvgMs)}</td>
        <td>${metric(m.rgaAvgMs)}/${m.rgaFailures ?? '-'}</td>
        <td>${metric(m.mppEncodeAvgMs)}/${m.mppEncodeFailures ?? '-'}/${m.mppRgaCopyInFrames ?? '-'}/${m.mppRgaCopyInFailures ?? '-'}/${m.mppCpuCopyInFallbacks ?? '-'}</td>
        <td>${metric(m.mppDecodeAvgMs)}/${m.mppDecodeFailures ?? '-'}/${m.mppDecodeFallbacks ?? '-'}</td>
        <td>${metric(m.mppCopyOutAvgMs)}/${m.mppDecodedFrames ?? '-'}/${m.mppCopyOutFrames ?? '-'}/${m.mppRgaCopyOutFrames ?? '-'}/${m.mppCpuCopyOutFallbacks ?? '-'}/${m.mppEarlyDroppedFrames ?? '-'}/${m.mppCopyOutFailures ?? '-'}</td>
        <td>${metric(m.osdAvgMs)}</td>
        <td>${metric(m.publishAvgMs)}</td>
        <td>${metric(m.firstFrameAvgMs)}/${metric(m.firstFrameMaxMs)}</td>
        <td>${m.activePreviewStreamsPeak ?? '-'}/${m.activePreviewPublishersPeak ?? '-'}</td>
        <td>${m.activeRawPreviewStreamsPeak ?? '-'}/${m.activeAlgorithmPreviewStreamsPeak ?? '-'}</td>
        <td>${m.srsStreamsPeak ?? '-'}/${m.srsClientsPeak ?? '-'}</td>
        <td>${m.previewStartsDelta ?? '-'}/${m.previewStopsDelta ?? '-'}/${m.previewFailuresDelta ?? '-'}</td>
      </tr>`;
    }).join('');

    return `<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Load Test Report - ${esc(r.scenarioName)}</title>
<style>
  body{font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;margin:24px;color:#1a1a1a}
  h1{font-size:20px} h2{font-size:16px;margin-top:28px;border-bottom:1px solid #ddd;padding-bottom:4px}
  table{border-collapse:collapse;width:100%;margin:8px 0}
  th,td{border:1px solid #ddd;padding:6px 10px;text-align:left;vertical-align:top}
  th{background:#f5f5f5}.pass{color:#16a34a;font-weight:600}
  .fail{color:#dc2626;font-weight:600}.na{color:#888}
  .badge{display:inline-block;padding:4px 12px;border-radius:4px;color:#fff;font-weight:600}
  .badge.pass{background:#16a34a}.badge.fail{background:#dc2626}.badge.warn{background:#f59e0b}
  .summary{background:#f8fafc;border:1px solid #cbd5e1;padding:12px 14px;border-radius:4px;margin:12px 0}
  .banner{padding:10px 14px;border-radius:4px;margin:12px 0}.warn{background:#fef3c7;border:1px solid #f59e0b}.error{background:#fee2e2;border:1px solid #dc2626}
  .note-table th{width:140px}
</style></head><body>
<h1>Load Test Report</h1>
<p>Overall result: <span class="badge ${runBadge.className}">${runBadge.label}</span>${r.status === 'aborted' ? ' <span class="badge fail">ABORTED</span>' : ''}</p>
<div class="summary"><strong>Conclusion</strong><br>${esc(summary.conclusion)}</div>
${abortedBanner}
${bottleneckBanner}
<h2>Evaluation Criteria</h2>
<table class="note-table">${interpretationRows.map(([k, v]) => `<tr><th>${esc(k)}</th><td>${esc(v)}</td></tr>`).join('')}</table>
<h2>Basic Information</h2>
<table>${baseRows.map(([k, v]) => `<tr><th>${esc(k)}</th><td>${esc(v)}</td></tr>`).join('')}</table>
<h2>Channel Results</h2>
<table>
  <tr><th>#</th><th>Channels</th><th>Hold</th><th>Target FPS (reference)</th><th>${throughputHeader}</th><th>Critical/end-to-end latency ms</th><th>Primary node latency ms</th><th>Average discard rate</th><th>Worst channel discard rate</th><th>Accelerator peak</th><th>Accelerator memory peak</th><th>CPU peak</th><th>Memory peak</th><th>Disk peak</th><th>Memory pool in use/allocated MiB/utilization</th><th>Result</th><th>Failure reasons</th></tr>
  ${stepRows}
</table>
<h2>Media and Preview Stage Metrics</h2>
<table>
  <tr><th>Channels</th><th>Preprocess ms</th><th>Infer ms</th><th>Postprocess ms</th><th>Color/Blob ms</th><th>Graph/Parse ms</th><th>RKNN prepare/submit ms</th><th>RKNN run/fetch/release/convert ms</th><th>RKNN total/failed</th><th>Detector total/wait/failed</th><th>Fast Fill/Resize/Crop count/CropDMA/CropHost/Map/hit/failed</th><th>Fallback Resize/Crop/Normalize/Compat</th><th>Bound input Bind/failed/frames/Copy ms/Sync ms/CopyMiB/Copy failed/Sync failed</th><th>RGA direct bind Bind/failed/Import count/ms/failed/frames/UINT8 fused frames/INT8 fallback frames/Requant count/ms/failed/Normalize bypass</th><th>MPP DMA-BUF Import/ms/failed/frames/fallback/source MiB</th><th>Output Native/Float/Compat/NativeMiB/FloatMiB</th><th>Quantized DFL/Class ms</th><th>Direct candidates calls/failed/scanned/decoded/Sum prefilter/skipped MiB</th><th>YOLO Post/NMS</th><th>RGA/failed</th><th>MPP encode ms/failed/RGA frames/RGA failed/CPU fallback</th><th>MPP decode/failed/fallback</th><th>Copy-out ms/decode/copy/RGA frames/CPU fallback/early drop/failed</th><th>OSD ms</th><th>Publish ms</th><th>First frame avg/process max ms</th><th>Preview streams/publishers peak</th><th>Raw/algorithm preview peak</th><th>SRS streams/clients peak</th><th>Start/stop/failure delta</th></tr>
  ${mediaRows}
</table>
<h2>Per-Task Summary</h2>
<table>
  <tr><th>Channels</th><th>Task</th><th>Strategy</th><th>Algorithm ID</th><th>Bindings</th><th>Min processing FPS</th><th>Min FPS attainment rate</th><th>Max missing rate</th><th>Average discard rate</th><th>Max primary node ms</th><th>Max critical/end-to-end ms</th></tr>
  ${taskRows}
</table>
<h2>Threshold Verdict Details</h2>
<table>
  <tr><th>Channels</th><th>Task</th><th>Strategy</th><th>Metric</th><th>Threshold</th><th>Measured</th><th>Result</th></tr>
  ${verdictRows}
</table>
</body></html>`;
  }
}

function formatTaskList(tasks, legacyAlgorithmId, legacyAlgorithmName) {
  if (!Array.isArray(tasks) || !tasks.length) {
    return `${legacyAlgorithmId ?? '-'} (${legacyAlgorithmName ?? '-'})`;
  }
  return tasks
    .map((task) => `${task.id}: ${task.algorithmId}${task.displayName ? ` (${task.displayName})` : ''}`)
    .join('; ');
}

function formatTargetFps(tasks, legacyTargetFps) {
  if (!Array.isArray(tasks) || !tasks.length) {
    return legacyTargetFps ?? 'not extracted';
  }
  return tasks.map((task) => `${task.id}=${task.targetFps ?? 'N/A'}`).join('; ');
}

function formatTaskStrategies(tasks) {
  if (!Array.isArray(tasks) || !tasks.length) return strategyForTaskType('cv').id;
  return tasks
    .map((task) => `${task.id}=${strategyForTaskType(task.type).id}`)
    .join('; ');
}

function formatPreviewProfile(profile) {
  if (!profile || profile.mode === 'none') return 'none (background inference)';
  return `${profile.mode}; streams=${profile.streamLimit ?? 'all'}; clients/stream=${profile.clientsPerStream ?? 1}`;
}

function metric(value, suffix = '') {
  return typeof value === 'number' && Number.isFinite(value) ? `${round(value, 3)}${suffix}` : '-';
}

function resolveSampleIntervalSec(runResult, samples) {
  const configured = Number(runResult.sampleIntervalSec);
  if (Number.isFinite(configured) && configured > 0) {
    return { seconds: configured, source: 'configured' };
  }

  // Legacy metrics did not persist sampleIntervalSec. Accept an inferred value
  // only when there are enough explicit hold deltas across the run to make the
  // estimate resistant to one partial/slow fuse window. New runs always use
  // the configured value above.
  const groups = new Map();
  for (const sample of samples ?? []) {
    if (sample?.phase !== 'hold') continue;
    const key = `${sample.stepIndex}::${sample.activeChannels}`;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(Number(sample.ts));
  }
  const deltas = [];
  for (const timestamps of groups.values()) {
    for (let index = 1; index < timestamps.length; index++) {
      const delta = timestamps[index] - timestamps[index - 1];
      if (Number.isFinite(delta) && delta > 0) deltas.push(delta / 1000);
    }
  }
  if (deltas.length < 10) return { seconds: null, source: 'unavailable' };
  deltas.sort((a, b) => a - b);
  const lowQuantile = deltas[Math.floor((deltas.length - 1) * 0.1)];
  return Number.isFinite(lowQuantile) && lowQuantile > 0
    ? { seconds: lowQuantile, source: 'legacy-inferred' }
    : { seconds: null, source: 'unavailable' };
}

function evaluateHoldWindow(step, samples, intervalInfo) {
  const sampleStepIndex = step.sampleStepIndex ?? step.index;
  const sampleChannels = Number(step.sampleChannels ?? step.channels);
  const holdSamples = (samples ?? []).filter((sample) =>
    sample?.stepIndex === sampleStepIndex
      && sample?.phase === 'hold'
      && Number(sample.activeChannels) === sampleChannels);
  const holdSec = Number(step.holdSec);
  const sampleIntervalSec = Number(intervalInfo?.seconds);
  const timestamps = holdSamples.map((sample) => Number(sample.ts));
  const timestampsValid = timestamps.length > 0
    && timestamps.every(Number.isFinite)
    && timestamps.every((value, index) => index === 0 || value > timestamps[index - 1]);
  const observedSpanSec = timestampsValid && timestamps.length > 1
    ? (timestamps.at(-1) - timestamps[0]) / 1000
    : 0;
  const gapsSec = timestampsValid
    ? timestamps.slice(1).map((value, index) => (value - timestamps[index]) / 1000)
    : [];
  const maxGapSec = gapsSec.length ? Math.max(...gapsSec) : null;
  const configured = Number.isFinite(holdSec) && holdSec > 0
    && Number.isFinite(sampleIntervalSec) && sampleIntervalSec > 0;
  const expectedSampleCount = configured
    ? Math.max(1, Math.floor((holdSec / sampleIntervalSec) + 1e-6))
    : null;
  const countComplete = expectedSampleCount != null
    && holdSamples.length >= expectedSampleCount;
  const jitterSec = configured ? Math.max(0.75, sampleIntervalSec * 0.35) : null;
  const minimumSpanSec = configured
    ? Math.max(0, holdSec - sampleIntervalSec - jitterSec)
    : null;
  const durationComplete = configured && timestampsValid
    && (expectedSampleCount === 1 || observedSpanSec >= minimumSpanSec);
  const cadenceComplete = configured && timestampsValid
    && (maxGapSec == null || maxGapSec <= (sampleIntervalSec * 2.5) + 0.25);
  const reasons = [];
  if (!configured) reasons.push('hold-configuration-unavailable');
  if (!holdSamples.length) reasons.push('no-explicit-hold-samples');
  if (holdSamples.length && !timestampsValid) reasons.push('invalid-hold-timestamps');
  if (configured && !countComplete) reasons.push('hold-sample-count-incomplete');
  if (configured && timestampsValid && !durationComplete) reasons.push('hold-duration-incomplete');
  if (configured && timestampsValid && !cadenceComplete) reasons.push('hold-sampling-gap');

  return {
    complete: configured && countComplete && durationComplete && cadenceComplete,
    configuredHoldSec: Number.isFinite(holdSec) ? holdSec : null,
    sampleIntervalSec: Number.isFinite(sampleIntervalSec) ? sampleIntervalSec : null,
    sampleIntervalSource: intervalInfo?.source ?? 'unavailable',
    sampleCount: holdSamples.length,
    expectedSampleCount,
    observedSpanSec: round(observedSpanSec, 3),
    maxGapSec: maxGapSec == null ? null : round(maxGapSec, 3),
    reasons,
  };
}

function assessStepExecutionEvidence(runResult, summary) {
  const holdWindow = summary.holdWindow
    ?? (summary.holdWindowComplete === true
      ? { complete: true, reasons: [] }
      : evaluateHoldWindow(
          summary.step ?? {},
          runResult.samples ?? [],
          resolveSampleIntervalSec(runResult, runResult.samples ?? []),
        ));
  const issues = [];
  if (holdWindow.complete !== true) {
    issues.push(...(holdWindow.reasons?.length
      ? holdWindow.reasons
      : ['incomplete-hold-window']));
  }

  const hasVlm = (runResult.tasks ?? []).some((task) => strategyForTask(task).id === 'vlm');
  const stepConfig = summary.step ?? {};
  const currentVlmBindings = stepConfig.currentVlmBindings;
  const needsVlmReadiness = hasVlm
    && (!Array.isArray(currentVlmBindings) || currentVlmBindings.length > 0);
  const readiness = stepConfig.vlmReadiness
    ?? (runResult.steps ?? []).find((step) =>
      step.index === (stepConfig.sourceIndex ?? stepConfig.index))?.vlmReadiness
    ?? null;
  const readinessComplete = !needsVlmReadiness
    || (readiness?.ready === true && readiness?.status === 'ready');
  if (!readinessComplete) issues.push('vlm-readiness-incomplete');

  return {
    complete: holdWindow.complete === true && readinessComplete,
    holdWindow,
    readinessComplete,
    issues,
  };
}

function isRuntimeThresholdBottleneck(bottleneck) {
  if (!bottleneck || bottleneck.phase !== 'hold') return false;
  if (bottleneck.source != null) return bottleneck.source === 'runtime-threshold';
  const reason = String(bottleneck.reason ?? '');
  if (/RunningDetail|unavailable|consecutive samples|60s average|\bmemory\b|\bCPU\b|\bNPU\b|discardRate\s*>|\bdisk\b|task.*bind|readiness|timed out/i.test(reason)) {
    return false;
  }
  return gateKindsFromBottleneck(bottleneck).size > 0;
}

function runtimeBottleneckMatchesFailure(bottleneck, failure) {
  if (!isRuntimeThresholdBottleneck(bottleneck) || !failure) return false;
  if (Number(bottleneck.channels) !== Number(failure.channels)) return false;
  const expectedStepIndex = failure.step?.sourceIndex ?? failure.step?.index;
  if (Number.isInteger(Number(bottleneck.stepIndex))
      && Number.isInteger(Number(expectedStepIndex))
      && Number(bottleneck.stepIndex) !== Number(expectedStepIndex)) {
    return false;
  }
  const runtimeKinds = gateKindsFromBottleneck(bottleneck);
  const failureKinds = gateKindsFromFailure(failure);
  return [...runtimeKinds].some((kind) => failureKinds.has(kind));
}

function gateKindsFromBottleneck(bottleneck) {
  const kinds = new Set();
  for (const gate of bottleneck?.gates ?? []) {
    const kind = normalizeGateKind(gate?.name);
    if (kind) kinds.add(kind);
  }
  for (const kind of gateKindsFromText(bottleneck?.reason)) kinds.add(kind);
  return kinds;
}

function gateKindsFromFailure(failure) {
  const kinds = new Set();
  for (const check of failure?.perThreshold ?? []) {
    if (check?.result !== 'FAIL') continue;
    const kind = normalizeGateKind(check.name);
    if (kind) kinds.add(kind);
  }
  for (const reason of failure?.reasons ?? []) {
    for (const kind of gateKindsFromText(reason)) kinds.add(kind);
  }
  return kinds;
}

function gateKindsFromText(value) {
  const text = String(value ?? '');
  const kinds = new Set();
  if (/fpsRatio|FPS attainment rate/i.test(text)) kinds.add('fps-ratio');
  if (/missingRate|sample missing|telemetry.*missing/i.test(text)) kinds.add('missing');
  if (/meanDiscard|avgDiscard|average discard/i.test(text)) kinds.add('discard');
  if (/packetDiscard|packet loss/i.test(text)) kinds.add('packet-discard');
  if (/\bdisk\b/i.test(text)) kinds.add('disk');
  if (/latency/i.test(text)) kinds.add('latency');
  if (!kinds.has('fps-ratio') && /\bfps\b/i.test(text)) kinds.add('throughput');
  return kinds;
}

function normalizeGateKind(name) {
  switch (name) {
    case 'minFpsRatio': return 'fps-ratio';
    case 'minThroughputFps':
    case 'baselineFpsFuse': return 'throughput';
    case 'maxMissingRate': return 'missing';
    case 'avgDiscardRate':
    case 'maxDiscardRate':
    case 'runtimeDiscardFuse': return 'discard';
    case 'maxPacketDiscardRate': return 'packet-discard';
    case 'maxDiskUsedPercent': return 'disk';
    case 'maxPrimaryLatencyMs':
    case 'maxAnalysisLatencyMs':
    case 'maxCriticalPathLatencyMs':
    case 'maxDetectorLatencyMs':
    case 'maxEndToEndLatencyMs': return 'latency';
    default: return null;
  }
}

function continuousPassingPrefix(stepSummaries) {
  const byChannels = new Map();
  for (const summary of stepSummaries) {
    if (!Number.isInteger(summary.channels) || summary.channels <= 0) continue;
    if (!byChannels.has(summary.channels)) byChannels.set(summary.channels, []);
    byChannels.get(summary.channels).push(summary);
  }

  const prefix = [];
  for (let channels = 1; byChannels.has(channels); channels++) {
    const rows = byChannels.get(channels);
    if (!rows.length || rows.some(
      (row) => row.pass !== true || row.executionEvidence?.complete === false,
    )) break;
    prefix.push(rows[0]);
  }
  return prefix;
}

function maxConfiguredChannels(runResult) {
  for (const profile of [runResult.steps, runResult.loadProfile]) {
    const channels = (profile ?? [])
      .map((step) => Number(step.channels))
      .filter((value) => Number.isInteger(value) && value > 0);
    if (channels.length) return Math.max(...channels);
  }
  return null;
}

function isContinuousChannelProfile(stepSummaries) {
  const channels = stepSummaries
    .map((s) => s.channels)
    .filter((v) => Number.isInteger(v))
    .sort((a, b) => a - b);
  if (!channels.length || channels[0] !== 1) return false;
  for (let i = 1; i < channels.length; i++) {
    if (channels[i] !== channels[i - 1] + 1) return false;
  }
  return true;
}

function buildReportSteps(runResult) {
  const samples = runResult.samples ?? [];
  const steps = runResult.steps ?? [];
  const reportSteps = [];
  const seenChannels = new Set();

  for (const step of steps) {
    const stepSamples = samples.filter((sample) => sample.stepIndex === step.index);
    const observedChannels = uniqueObservedChannels(stepSamples);

    const shouldExpand = observedChannels.length > 1
      && observedChannels.some((channels) => channels < step.channels);
    const channelsToReport = shouldExpand ? observedChannels : [step.channels];

    for (const channels of channelsToReport) {
      if (seenChannels.has(channels)) continue;
      seenChannels.add(channels);
      const qualified = stepSamples.some((sample) =>
        Number(sample.activeChannels) === channels && sample.phase === 'hold');
      reportSteps.push({
        ...step,
        index: channels - 1,
        sourceIndex: step.index,
        channels,
        targetChannels: step.channels,
        sampleStepIndex: step.index,
        sampleChannels: channels,
        qualified,
      });
    }
  }

  return reportSteps.sort((a, b) => a.channels - b.channels);
}

function uniqueObservedChannels(samples) {
  return [...new Set(
    samples
      .map((s) => Number(s.activeChannels))
      .filter((v) => Number.isInteger(v) && v > 0),
  )].sort((a, b) => a - b);
}

function normalizeBottleneck(bottleneck, stepSummaries) {
  if (!bottleneck) return null;
  const stepRows = stepSummaries.filter((s) => !s.skipped);
  if (!stepRows.length) return bottleneck;

  const channels = stepRows.map((s) => s.channels).filter((v) => Number.isInteger(v));
  if (!channels.length) return bottleneck;

  const matchingRow = stepRows.find((s) => s.channels === bottleneck.channels);
  if (matchingRow) {
    return {
      ...bottleneck,
      stepIndex: matchingRow.step.index,
      stepNumber: matchingRow.step.index + 1,
    };
  }

  const maxObserved = Math.max(...channels);
  if (Number.isInteger(bottleneck.channels) && maxObserved < bottleneck.channels) {
    const observedRow = stepRows.find((s) => s.channels === maxObserved);
    return {
      ...bottleneck,
      stepIndex: observedRow?.step.index ?? bottleneck.stepIndex,
      stepNumber: observedRow ? observedRow.step.index + 1 : bottleneck.stepNumber,
      targetChannels: bottleneck.targetChannels ?? bottleneck.channels,
      channels: maxObserved,
    };
  }

  return bottleneck;
}

function reportBaselineFps(runResult, stepSummaries) {
  const oneChannel = stepSummaries.find((s) => s.channels === 1 && !s.skipped);
  return oneChannel?.minFpsAcross ?? runResult.baselineFps;
}

function formatPercent(v) {
  return `${round(Number(v) * 100, 2)}%`;
}

function formatMib(bytes) {
  return typeof bytes === 'number' ? round(bytes / (1024 * 1024), 1) : '-';
}

function round(v, digits) {
  const f = 10 ** digits;
  return Math.round(v * f) / f;
}

function estimateSampleIntervalSec(samples) {
  const deltas = [];
  for (let i = 1; i < samples.length; i++) {
    const prev = samples[i - 1];
    const curr = samples[i];
    if (prev?.stepIndex !== curr?.stepIndex) continue;
    const delta = Number(curr?.ts) - Number(prev?.ts);
    if (Number.isFinite(delta) && delta > 0) deltas.push(delta / 1000);
  }
  if (!deltas.length) return NaN;

  deltas.sort((a, b) => a - b);
  const mid = Math.floor(deltas.length / 2);
  return deltas.length % 2 ? deltas[mid] : (deltas[mid - 1] + deltas[mid]) / 2;
}
