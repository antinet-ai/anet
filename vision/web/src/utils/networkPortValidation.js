/**
 * Check that an MQTT port is a decimal integer from 1 to 65535; used before submitting network settings.
 */
export const isValidMqttPort = value => {
  const text = String(value ?? '')
  if (!/^\d+$/.test(text)) return false
  const port = Number(text)
  return Number.isInteger(port) && port >= 1 && port <= 65535
}
