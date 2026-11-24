/**
 * Validate an optional DNS address; before the network settings form is submitted, accept an empty value or a valid unicast IPv4 address.
 * The address must use the standard four-part decimal form without leading zeros; the first part is 1 to 223 and the others 0 to 255.
 */
export function isValidOptionalDnsAddress(value) {
  if (!value) return true
  const parts = value.split('.')
  if (parts.length !== 4 || parts.some(part => !/^(0|[1-9]\d*)$/.test(part))) return false
  const numbers = parts.map(Number)
  return numbers[0] >= 1 && numbers[0] <= 223 &&
    numbers.slice(1).every(number => number >= 0 && number <= 255)
}
