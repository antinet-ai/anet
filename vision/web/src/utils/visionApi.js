// The console reaches the vision worker only through anet-serve (specs/0042):
// a person's session lives in an HttpOnly cookie the service sets at login,
// and every call that changes state carries the header the service checks
// against cross-site requests.

const ROUTE_PREFIX = '/gtw/vision/'
const SERVICE_ROUTE_PREFIX = '/v1/vision/api/'
const CHUNK_UPLOAD_ROUTE = 'management/uploadchunk'
const SIGNED_IN_KEY = 'signedIn'

export const LOGIN_PATH = '/v1/login'
export const LOGOUT_PATH = '/v1/logout'
export const PASSWORD_PATH = '/v1/password'
export const EVENTS_PATH = '/v1/vision/events'
export const REQUEST_CHECK_HEADER = 'X-Anet-Request'

export const serviceRoute = url => {
  if (typeof url !== 'string' || !url.startsWith(ROUTE_PREFIX)) return null
  const route = url.slice(ROUTE_PREFIX.length)
  if (!route) throw new TypeError(`the vision route in ${url} is empty`)
  return route
}

// Vision routes take POST, apart from the chunk upload, which takes PUT; the
// imported console sent a few reads as GET without a body.
export const serviceRequest = ({ url, method }) => {
  const route = serviceRoute(url)
  if (route === null) return { url, method }
  const isChunkUpload = route.toLowerCase() === CHUNK_UPLOAD_ROUTE
  return {
    url: `${SERVICE_ROUTE_PREFIX}${route}`,
    method: isChunkUpload ? 'put' : 'post'
  }
}

export const serviceHeaders = () => ({ [REQUEST_CHECK_HEADER]: '1' })

// The flag only steers the router; the cookie is the credential and the
// service refuses every call without it.
export const markSignedIn = account => {
  localStorage.setItem(SIGNED_IN_KEY, '1')
  localStorage.setItem('account', account)
}

export const isSignedIn = () => localStorage.getItem(SIGNED_IN_KEY) === '1'

export const forgetSession = () => {
  localStorage.removeItem(SIGNED_IN_KEY)
  localStorage.removeItem('account')
  localStorage.removeItem('platformType')
  localStorage.removeItem('runMode')
  localStorage.removeItem('playedCameraList')
  localStorage.removeItem('dialog')
}

// The login page of the console on another address of this service, as after
// a change of the machine's address; by default the current one.
export const consoleLoginUrl = (hostname = window.location.hostname) => {
  const port = window.location.port ? `:${window.location.port}` : ''
  return `${window.location.protocol}//${hostname}${port}${import.meta.env.BASE_URL}#/boxLogin`
}

const postJson = async (path, body) => {
  const response = await fetch(path, {
    method: 'POST',
    credentials: 'same-origin',
    headers: { 'Content-Type': 'application/json', ...serviceHeaders() },
    body: JSON.stringify(body)
  })
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}))
    const error = new Error(payload?.error?.message || `${path} answered ${response.status}`)
    error.status = response.status
    error.payload = payload
    throw error
  }
  return response
}

export const login = async (name, password) => {
  await postJson(LOGIN_PATH, { name, password })
  markSignedIn(name)
}

export const logout = async () => {
  try {
    await postJson(LOGOUT_PATH, {})
  } finally {
    forgetSession()
  }
}

export const changePassword = (currentPassword, newPassword) =>
  postJson(PASSWORD_PATH, { current_password: currentPassword, new_password: newPassword })

// A vision route that answers with a file, saved under the given name.
export const downloadVisionFile = async (url, body, fileName) => {
  const { url: path, method } = serviceRequest({ url, method: 'post' })
  const response = await fetch(path, {
    method: method.toUpperCase(),
    credentials: 'same-origin',
    headers: { 'Content-Type': 'application/json', ...serviceHeaders() },
    body: JSON.stringify(body)
  })
  if (!response.ok) {
    const error = new Error(`${path} answered ${response.status}`)
    error.status = response.status
    throw error
  }
  const blob = await response.blob()
  const link = document.createElement('a')
  const objectUrl = URL.createObjectURL(blob)
  link.href = objectUrl
  link.download = fileName
  link.click()
  URL.revokeObjectURL(objectUrl)
}

// The address a live view plays from: the service's HTTP-FLV route on this
// origin, which ends the view when the player closes it (specs/0043).
const LIVE_PATH = '/v1/vision/live/'

export const liveStreamUrl = stream => {
  if (stream?.protocol !== 'http-flv' || typeof stream.flvUrl !== 'string' ||
      !stream.flvUrl.startsWith(LIVE_PATH)) {
    throw new Error(`the worker answered a live view that is not the service's HTTP-FLV route: ${JSON.stringify(stream)}`)
  }
  return new URL(stream.flvUrl, window.location.origin).href
}

// Vision events arrive as server-sent events named "vision", each the JSON
// the worker pushed; the browser reconnects on its own after a drop.
export const openVisionEvents = onEvent => {
  const source = new EventSource(EVENTS_PATH, { withCredentials: true })
  source.addEventListener('vision', message => {
    onEvent(JSON.parse(message.data))
  })
  return source
}
