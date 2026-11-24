import { request } from '@/utils/request'

export default {
  // Request a preview task
  boxRequestLiveStream(data) {
    return request({
      url: '/gtw/vision/LiveStream/RequestLiveStream',
      method: 'post',
      data
    })
  },
  // Get dashboard popup settings
  queryPopUpParam(data) {
    return request({
      url: '/gtw/vision/System/QueryPopUpParam',
      method: 'post',
      data
    })
  },
  // Set dashboard popup settings
  setPopUpParam(data) {
    return request({
      url: '/gtw/vision/System/SetPopUpParam',
      method: 'post',
      data
    })
  }
}
