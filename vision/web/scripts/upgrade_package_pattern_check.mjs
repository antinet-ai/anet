import assert from 'node:assert/strict'

import { isSupportedUpgradePackageName } from '../src/utils/upgradePackage.js'

const accepted = [
  'anet-vision-V1.0.0-0123456789abcdef0123456789abcdef.tar.gz',
  'anet-vision-v1.0.0-0123456789ABCDEF0123456789ABCDEF.tar.gz'
]

const rejected = [
  '',
  'anet-vision-V1.0.0.tar.gz',
  'anet-vision-V1.0.0-0123456789abcdef0123456789abcde.tar.gz',
  'anet-vision-release-a.tar.gz',
  'anet-vision-release-Ab.tar.gz',
  'anet-vision-release-../escape.tar.gz',
  `anet-vision-release-${'a'.repeat(65)}.tar.gz`
]

for (const name of accepted) {
  assert.equal(isSupportedUpgradePackageName(name), true, `expected accepted: ${name}`)
}
for (const name of rejected) {
  assert.equal(isSupportedUpgradePackageName(name), false, `expected rejected: ${name}`)
}
