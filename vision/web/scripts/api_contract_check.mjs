import assert from 'node:assert/strict'
import { loadBehaviorModule } from './helpers/load_behavior_module.mjs'

const calls = []
const result = Promise.resolve({ resCode: 1 })
const { default: api } = await loadBehaviorModule('api/index.js', {
  mocks: { '@/utils/request': { request: config => { calls.push(config); return result } } }
})

const cases = [
  ['dologin', '/gtw/vision/login/dologin'],
  ['algorithmInquire', '/gtw/vision/algorithm/page'],
  ['getChannelList', '/gtw/vision/camera/page'],
  ['queryDocumentUrl', '/gtw/vision/System/QueryDocumentUrl'],
  ['uploadAtomicModelTemp', '/gtw/vision/atomic/model/uploadTemp'],
  ['cancelAtomicModelUpload', '/gtw/vision/atomic/model/cancelUpload', { silentError: true }],
  ['boxAlgorithmUpload', '/gtw/vision/algorithm/Upload'],
  ['boxSwitchTask', '/gtw/vision/Task/SwitchTask'],
  ['boxDeleteTask', '/gtw/vision/task/delete'],
  ['boxDeleteEvent', '/gtw/vision/event/delete', { silentError: true }],
  ['queryTimeTemplatePage', '/gtw/vision/schedule/Page'],
  ['boxRecaptureImage', '/gtw/vision/Camera/GetPicture'],
  ['queryThingsLibInfo', '/gtw/vision/ThingsLibrary/QueryThingsLibInfo'],
  ['queryPersonLibInfo', '/gtw/vision/BodyLibrary/QueryPersonLibInfo'],
  ['queryFaceLibInfo', '/gtw/vision/Library/QueryFaceLibInfo'],
  ['boxUpdateAlgorithmLayout', '/gtw/vision/algorithm/update'],
  ['boxDeleteAlgorithmLayout', '/gtw/vision/algorithm/delete'],
  ['installModelAuthorization', '/gtw/vision/System/InstallModelAuthorization'],
  ['pTaskCreate', '/gtw/vision/visionhost/PTaskCreate', { timeout: 120000 }]
]
for (const [name, url, options = {}] of cases) {
  const data = { id: 0, name: 'Test "quoted"', values: [] }
  assert.equal(api[name](data), result, `${name} must return the request promise`)
  const config = calls.pop()
  assert.equal(config.data, data, `${name} must forward the original payload`)
  assert.deepEqual(JSON.parse(JSON.stringify(config)), { url, method: 'post', data, ...options })
}
assert.equal(api.getUploadCapabilities(), result)
assert.deepEqual(JSON.parse(JSON.stringify(calls.pop())), {
  url: '/gtw/vision/atomic/model/uploadCapabilities', method: 'post', data: {}, silentError: true
})
assert.equal(api.exportAlgorithmLayout(), '/gtw/vision/algorithm/layout/export')
assert.equal(api.queryModelAuthorization(), result)
assert.deepEqual(JSON.parse(JSON.stringify(calls.pop())), {
  url: '/gtw/vision/System/QueryModelAuthorization', method: 'post', data: {}
})
assert.equal(api.exportSingleAlg(), '/gtw/vision/algorithm/layout/exportSingleAlg')
assert.equal(api.exportModelConfig(), '/gtw/vision/atomic/model/exportConfig')
assert.equal(calls.length, 0, 'URL helpers must not send a request')
console.log('API contract checks passed (merged exports, payloads, options and URL helpers)')
