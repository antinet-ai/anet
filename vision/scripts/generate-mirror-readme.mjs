#!/usr/bin/env node

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const repositoryRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const sourcePath = path.join(repositoryRoot, 'README.zh-CN.md');
const targetPath = path.join(repositoryRoot, 'Readme.osc.md');
const checkMode = process.argv.includes('--check');
const generatedHeader = '<!-- Generated from README.zh-CN.md by scripts/generate-mirror-readme.mjs. Do not edit directly. -->\n\n';
const githubCloneCommand = 'git clone https://github.com/antinet-ai/anet-vision.git';
const mirrorCloneCommand = 'git clone https://mirror.com/antinet-ai/anet-vision.git';

const replacements = [
  {
    source: '<https://github.com/user-attachments/assets/96eeba7e-5b00-4c54-97b3-3ee4571cd5a0>',
    target: [
      '![AnetVision 产品概览视频封面](https://www.antinet.ai/zh/demos/#overview)',
      '',
      '▶ 在官网播放产品概览'
    ].join('\n')
  },
  {
    source: '<https://github.com/user-attachments/assets/c9673081-ad73-4455-9486-1a3021358cdd>',
    target: [
      '![AnetVision 可视化管线视频封面](https://www.antinet.ai/zh/demos/#pipeline)',
      '',
      '▶ 在官网播放可视化管线演示'
    ].join('\n')
  },
  {
    source: '<https://github.com/user-attachments/assets/f47b541e-0d01-437d-86e1-4183f6e610fd>',
    target: [
      '![AnetVision DINO 与 VLM 视频封面](https://www.antinet.ai/zh/demos/#vlm-dino)',
      '',
      '▶ 在官网播放 DINO 与 VLM 演示'
    ].join('\n')
  },
  {
    source: githubReleaseBadge,
    target: mirrorReleaseBadge
  },
  {
    source: githubCloneCommand,
    target: mirrorCloneCommand,
    expectedOccurrences: 1
  }
];

const source = fs.readFileSync(sourcePath, 'utf8');
let body = source;

for (const replacement of replacements) {
  const occurrences = countOccurrences(body, replacement.source);
  const expectedOccurrences = replacement.expectedOccurrences ?? 1;
  if (occurrences !== expectedOccurrences) {
    fail('Expected ' + expectedOccurrences + ' source pattern occurrence(s), found ' + occurrences + ': ' + replacement.source);
  }
  body = body.split(replacement.source).join(replacement.target);
}

const generated = generatedHeader + body;
if (generated.includes('github.com/user-attachments')) {
  fail('Generated Mirror README still contains GitHub attachment media');
}

if (checkMode) {
  if (!fs.existsSync(targetPath)) fail('Readme.osc.md is missing; run npm run mirror:readme:generate');
  const actual = fs.readFileSync(targetPath, 'utf8');
  if (actual !== generated) fail('Readme.osc.md is stale; run npm run mirror:readme:generate');
  console.log('Mirror README check passed: generated copy is current, clone commands and the release badge route to Mirror, and all 3 videos route to official playback pages.');
} else {
  fs.writeFileSync(targetPath, generated);
  console.log('Generated Readme.osc.md from README.zh-CN.md with Mirror clone and release entry points plus 3 official video-page replacements.');
}

function countOccurrences(content, value) {
  return content.split(value).length - 1;
}

function fail(message) {
  console.error('Mirror README generation failed: ' + message);
  process.exit(1);
}
