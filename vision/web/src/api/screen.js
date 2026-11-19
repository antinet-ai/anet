import { request } from '@/utils/request'

export default {
  //  请求预览任务
  boxRequestLiveStream(data) {
    return request({
      url: '/gtw/vision/LiveStream/RequestLiveStream',
      method: 'post',
      data
    })
  },
  // 视频心跳
  boxStreamKeepAlive(data) {
    return request({
      url: '/gtw/vision/LiveStream/StreamKeepAlive',
      method: 'post',
      data
    })
  },
  // 预览任务停止
  boxStreamStop(data) {
    return request({
      url: '/gtw/vision/LiveStream/StreamStop',
      method: 'post',
      data
    })
  },
  // 大屏展示弹窗参数获取
  queryPopUpParam(data) {
    return request({
      url: '/gtw/vision/System/QueryPopUpParam',
      method: 'post',
      data
    })
  },
  // 大屏展示弹窗参数设置
  setPopUpParam(data) {
    return request({
      url: '/gtw/vision/System/SetPopUpParam',
      method: 'post',
      data
    })
  }
}
