import { request } from '@/utils/request'

export default {
  // Query all algorithms and the configured algorithms
  selectAllAlgorithmInfo: data => {
    return request({
      url: '/gtw/vision/task/selectAllAlgorithmInfo',
      method: 'post',
      data
    })
  },
  // Query algorithm configuration by channel ID and algorithm ID
  selectConfigByAlgorithmId: data => {
    return request({
      url: '/gtw/vision/task/selectConfigByAlgorithmId',
      method: 'post',
      data
    })
  },
  // Fetch the image again
  recaptureImage: data => {
    return request({
      url: '/gtw/vision/task/recaptureImage',
      method: 'post',
      data,
      timeout: 30000
    })
  },
  // Save algorithm configuration
  saveOrUpdate: data => {
    return request({
      url: '/gtw/vision/task/saveOrUpdate',
      method: 'post',
      data,
      timeout: 30000
    })
  },
  // Task management: list channels that enable a given algorithm
  listChannel(data) {
    return request({
      url: '/gtw/vision/task/listChannel',
      method: 'post',
      data
    })
  },
  // Task management: apply task parameters in bulk
  applyParamsBatch(data) {
    return request({
      url: '/gtw/vision/task/applyParamsBatch',
      method: 'post',
      data
    })
  },
  // Task management: look up channelId by channelCode
  channelCodeDetail(data) {
    return request({
      url: '/gtw/vision/videoDevice/channel/detail',
      method: 'post',
      data
    })
  },
  // Add a channel
  boxAddCamera: data => {
    return request({
      url: '/gtw/vision/Camera/Add',
      method: 'post',
      data
    })
  },
  // Update a channel
  boxUpdateCamera: data => {
    return request({
      url: '/gtw/vision/Camera/Update',
      method: 'post',
      data
    })
  },
  // Fetch a snapshot from the device
  boxRecaptureImage: data => {
    return request({
      url: '/gtw/vision/Camera/GetPicture',
      method: 'post',
      data
    })
  },
  // Start or stop a task
  boxSwitchTask: data => {
    return request({
      url: '/gtw/vision/Task/SwitchTask',
      method: 'post',
      data
    })
  },
  // Create a video file channel
  boxAddVideoChannel: data => {
    return request({
      url: '/gtw/vision/Camera/AddVideo',
      method: 'post',
      data
    })
  },
  // Upload an algorithm package to the device
  boxAlgorithmUpload: data => {
    return request({
      url: '/gtw/vision/algorithm/Upload',
      method: 'post',
      data
    })
  },
  // Delete a service from the device
  boxDeleteTask: data => {
    return request({
      url: '/gtw/vision/task/delete',
      method: 'post',
      data
    })
  },
  // Delete channels (bulk)
  boxBatchDeleteCamera: data => {
    return request({
      url: '/gtw/vision/Camera/BatchDelete',
      method: 'post',
      data
    })
  },
  // Delete tasks (bulk)
  boxBatchdeleteTask: data => {
    return request({
      url: '/gtw/vision/Task/batchdelete',
      method: 'post',
      data
    })
  },
  // Task management: start or stop tasks (bulk)
  boxBatchSwitchTask: data => {
    return request({
      url: '/gtw/vision/Task/BatchSwitchTask',
      method: 'post',
      data
    })
  },
  // Delete an atomic model
  deleteAtomicModel: data => {
    return request({
      url: '/gtw/vision/atomic/model/delete',
      method: 'post',
      data
    })
  },
  // Update an atomic model
  updateAtomicModel: data => {
    return request({
      url: '/gtw/vision/atomic/model/update',
      method: 'post',
      data
    })
  },
  // List USB cameras
  queryUsbCameraList: data => {
    return request({
      url: '/gtw/vision/Camera/QueryUsbCameraList',
      method: 'post',
      data
    })
  },
}
