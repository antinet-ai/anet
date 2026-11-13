import { request } from '@/utils/request'

export default {
  // 人脸底库
  // 添加脸库
  modifyFaceLib(data) {
    return request({
      url: '/gtw/vision/Library/ModifyFaceLib',
      method: 'post',
      data
    })
  },
  // 查询脸库信息
  queryFaceLibInfo(data) {
    return request({
      url: '/gtw/vision/Library/QueryFaceLibInfo',
      method: 'post',
      data
    })
  },
  // 删除脸库
  deleteFaceLib(data) {
    return request({
      url: '/gtw/vision/Library/DeleteFaceLib',
      method: 'post',
      data
    })
  },
  // 查询脸库列表
  queryFaces(data) {
    return request({
      url: '/gtw/vision/Library/QueryFaces',
      method: 'post',
      data
    })
  },
  // 添加人脸
  modifyFacePicLib(data) {
    return request({
      url: '/gtw/vision/Library/ModifyFacePicLib',
      method: 'post',
      data
    })
  },
  // 删除人脸
  boxDeletePerson(data) {
    return request({
      url: '/gtw/vision/Library/DeletePerson',
      method: 'post',
      data
    })
  },
  queryImportStatus(data) {
    return request({
      url: '/gtw/vision/File/QueryImportStatus',
      method: 'post',
      data
    })
  },
  boxImportFile(data) {
    return request({
      url: '/gtw/vision/File/ImportFile',
      method: 'post',
      data
    })
  },

  // 工服底库
  // 添加工服底库
  modifyPersonLib(data) {
    return request({
      url: '/gtw/vision/BodyLibrary/ModifyPersonLib',
      method: 'post',
      data
    })
  },
  // 查询工服底库信息
  queryPersonLibInfo(data) {
    return request({
      url: '/gtw/vision/BodyLibrary/QueryPersonLibInfo',
      method: 'post',
      data
    })
  },
  // 删除工服库
  deletePersonLib(data) {
    return request({
      url: '/gtw/vision/BodyLibrary/DeletePersonLib',
      method: 'post',
      data
    })
  },
  // 查询工服底库列表
  queryPersonPictures(data) {
    return request({
      url: '/gtw/vision/BodyLibrary/QueryPersonPictures',
      method: 'post',
      data
    })
  },
  // 检测工服照片
  detectPerson(data) {
    return request({
      url: '/gtw/vision/BodyLibrary/DetectPerson',
      method: 'post',
      data
    })
  },
  // 添加工服照片
  addLibPerson(data) {
    return request({
      url: '/gtw/vision/BodyLibrary/AddLibPerson',
      method: 'post',
      data
    })
  },
  // 删除工服
  deleteLibPerson(data) {
    return request({
      url: '/gtw/vision/BodyLibrary/DeleteLibPerson',
      method: 'post',
      data
    })
  },
  // 抓图
  getPersonPicture(data) {
    return request({
      url: '/gtw/vision/BodyLibrary/GetPersonPicture',
      method: 'post',
      data
    })
  },

  // 物品库
  // 查询物品库
  queryThingsLibInfo(data) {
    return request({
      url: '/gtw/vision/ThingsLibrary/QueryThingsLibInfo',
      method: 'post',
      data
    })
  },
  // 修改物品库
  modifyThingsLib(data) {
    return request({
      url: '/gtw/vision/ThingsLibrary/ModifyThingsLib',
      method: 'post',
      data
    })
  },
  // 删除物品库
  deleteThingsLib(data) {
    return request({
      url: '/gtw/vision/ThingsLibrary/DeleteThingsLib',
      method: 'post',
      data
    })
  },
  // 查询物品库列表
  queryThingsPictures(data) {
    return request({
      url: '/gtw/vision/ThingsLibrary/QueryThingsPictures',
      method: 'post',
      data
    })
  },
  // 添加物品库
  addLibThings(data) {
    return request({
      url: '/gtw/vision/ThingsLibrary/AddLibThings',
      method: 'post',
      data
    })
  },
  // 获取物品照片
  getThingsPicture(data) {
    return request({
      url: '/gtw/vision/ThingsLibrary/GetThingsPicture',
      method: 'post',
      data
    })
  },
  // 删除物品照片
  deleteLibThings(data) {
    return request({
      url: '/gtw/vision/ThingsLibrary/DeleteLibThings',
      method: 'post',
      data
    })
  }
}