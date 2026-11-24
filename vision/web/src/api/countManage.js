import { request } from '@/utils/request'
export default {
  // Paged list for algorithm management
  algorithmInquire: data => {
    return request({
      url: '/gtw/vision/algorithm/page',
      method: 'post',
      data
    })
  },
  // Orchestration actions
  atomicActionList: (data) => {
    return request({
      url: '/gtw/vision/atomic/action/list',
      method: 'post',
      data
    })
  },
  // Query the atomic model list
  atomicModelList: (data) => {
    return request({
      url: '/gtw/vision/atomic/model/list',
      method: 'post',
      data
    })
  },
  // Orchestrated algorithm details
  algorithmLayoutDetail: (data) => {
    return request({
      url: '/gtw/vision/algorithm/layout/detail',
      method: 'post',
      data
    })
  },
  // Save an orchestrated algorithm
  saveAlgorithmLayout: (data) => {
    return request({
      url: '/gtw/vision/algorithm/layout/save',
      method: 'post',
      data
    })
  },
  // List scene algorithms
  algorithmLayoutList: (data) => {
    return request({
      url: '/gtw/vision/algorithm/layout/list',
      method: 'post',
      data
    })
  },
  // Add a scene algorithm
  addAlgorithmLayout: (data) => {
    return request({
      url: '/gtw/vision/algorithm/add',
      method: 'post',
      data
    })
  },
  boxUpdateAlgorithmLayout: (data) => {
    return request({
      url: '/gtw/vision/algorithm/update',
      method: 'post',
      data
    })
  },
  boxDeleteAlgorithmLayout: (data) => {
    return request({
      url: '/gtw/vision/algorithm/delete',
      method: 'post',
      data
    })
  },
  // Export an orchestrated algorithm
  exportAlgorithmLayout: () => {
    return '/gtw/vision/algorithm/layout/export'
  },
  // Paged query of atomic models
  getAtomicModelPage: (data) => {
    return request({
      url: '/gtw/vision/atomic/model/page',
      method: 'post',
      data
    })
  },
  syncAlgParamToTaskConfig: (data) => {
    return request({
      url: '/gtw/vision/task/syncAlgParamToTaskConfig',
      method: 'post',
      data
    })
  },
  exportSingleAlg: () => {
    return '/gtw/vision/algorithm/layout/exportSingleAlg'
  },
  // Create an image analysis task
  pTaskCreate: data => {
    return request({
      url: '/gtw/vision/visionhost/PTaskCreate',
      method: 'post',
      data,
      timeout: 120000
    })
  },
  // Cancel an image analysis task
  pTaskCancle: data => {
    return request({
      url: '/gtw/vision/visionhost/PTaskCancle',
      method: 'post',
      data,
      timeout: 30000
    })
  },
  // Image analysis
  imageAnalysis: data => {
    return request({
      url: '/gtw/vision/visionhost/PTaskDetectPic',
      method: 'post',
      data,
      timeout: 60000
    })
  },
  // Query atomic model configuration
  getModelConfig: (data) => {
    return request({
      url: '/gtw/vision/atomic/model/getConfig',
      method: 'post',
      data
    })
  },
  // Save atomic model configuration
  saveModelConfig: (data) => {
    return request({
      url: '/gtw/vision/atomic/model/saveConfig',
      method: 'post',
      data
    })
  },
  // Export atomic model configuration
  exportModelConfig: () => {
    return '/gtw/vision/atomic/model/exportConfig'
  },
  // Upload atomic model configuration
  uploadAtomicModelTemp: (data) => {
    return request({
      url: '/gtw/vision/atomic/model/uploadTemp',
      method: 'post',
      data,
    })
  },
  cancelAtomicModelUpload: (data) => {
    return request({
      url: '/gtw/vision/atomic/model/cancelUpload',
      method: 'post',
      data,
      silentError: true
    })
  },
  getUploadCapabilities: () => {
    return request({
      url: '/gtw/vision/atomic/model/uploadCapabilities',
      method: 'post',
      data: {},
      silentError: true
    })
  },
  // Add an atomic model
  addAtomicModel: (data) => {
    return request({
      url: '/gtw/vision/atomic/model/add',
      method: 'post',
      data
    })
  },
  // Import a model
  importModel: (data) => {
    return request({
      url: '/gtw/vision/atomic/model/importModel',
      method: 'post',
      data
    })
  },
}
