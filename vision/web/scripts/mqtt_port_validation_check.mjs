import assert from 'node:assert/strict'
import test from 'node:test'

const validationModule = await import('../src/utils/networkPortValidation.js').catch(() => ({}))
const { isValidMqttPort } = validationModule

test('MQTT port validation rejects values outside the TCP port range', () => {
  assert.equal(typeof isValidMqttPort, 'function')
  assert.equal(isValidMqttPort('0'), false)
  assert.equal(isValidMqttPort('65536'), false)
  assert.equal(isValidMqttPort('-1'), false)
})

test('MQTT port validation accepts decimal integers within the range', () => {
  assert.equal(typeof isValidMqttPort, 'function')
  assert.equal(isValidMqttPort('1'), true)
  assert.equal(isValidMqttPort('1883'), true)
  assert.equal(isValidMqttPort('65535'), true)
})
