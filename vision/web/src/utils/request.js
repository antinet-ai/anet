import axios from 'axios'
import { message } from '@/utils/message'
import { currentLocale, t, translateApiMessage } from '@/i18n'
import { formatActionableApiError, normalizeApiError } from '@/utils/apiError'
import { forgetSession, serviceHeaders, serviceRequest } from '@/utils/visionApi'

const longTimeoutApi = [
  '/gtw/vision/System/ExportFile',
  '/gtw/vision/System/Upgrade',
  '/gtw/vision/System/CheckUpgradeSpace',
  '/gtw/vision/File/ImportFile',
  '/gtw/vision/Camera/AddVideo',
  '/gtw/vision/atomic/model/uploadTemp',
  '/gtw/vision/atomic/model/upload',
  '/gtw/vision/atomic/model/add',
  '/gtw/vision/atomic/model/importModel',
  '/gtw/vision/algorithm/Upload',
  '/gtw/vision/algorithm/version/add'
]

const service = axios.create({
  baseURL: '/',
  withCredentials: true,
  timeout: 1000 * 20 // request timeout
})

/**
 * Request interceptor: attaches request parameters
 */
service.interceptors.request.use(config => {
  config.headers.fileMode = 1 // Ask the backend to return relative paths
  config.headers.lang = currentLocale.value.replace('-', '_')
  config.headers['Accept-Language'] = currentLocale.value
  Object.assign(config.headers, serviceHeaders())
  if (longTimeoutApi.includes(config.url)) {
    config.timeout = 1000 * 60 * 10  // 
  }
  return { ...config, ...serviceRequest(config) }
}, error => {
  return Promise.reject(error)
})

/**
 * Response interceptor: handles responses
 */

const clearLoginInfo = () => {
  forgetSession()
  // Navigate with the hash router
  window.location.hash = '#/boxLogin'
}

export const request = params => {
  return new Promise((resolve, reject) => {
    const suppressAuthRedirect = params.suppressAuthRedirect === true
    service(params)
      .then(res => {
        const data = res?.data || {}
        const resCode = data?.resCode
        const apiError = formatActionableApiError(data, translateApiMessage, t)
        const msgCode = apiError.code
        if (resCode === 1) {
          resolve(data)
        } else {
          if (msgCode === '10005' && !suppressAuthRedirect) {
            message.error(t('api.loginExpired'))
            clearLoginInfo()
          } else if (msgCode !== '10005' && !params.silentError) {
            message.error(apiError.displayMessage)
          }
          reject(data)
        }
      })
      .catch(err => {
        const normalized = normalizeApiError(err)
        const status = normalized.status
        const msgCode = normalized.code
        if (status === 401 || msgCode === '10005') {
          if (!suppressAuthRedirect) {
            message.error(t('api.loginExpired'))
            clearLoginInfo()
          }
          return reject(err)
        }
        if (err?.response && status >= 400) {
          if (params.url === '/gtw/vision/System/QueryDeviceStatus') return reject(err)
          if (!params.silentError) {
            const actionable = formatActionableApiError(err, translateApiMessage, t)
            message.error(actionable.displayMessage || t('api.networkError'))
          }
          return reject(err)
        }
        return reject(err)
      })
  })
}
