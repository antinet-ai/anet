import { request } from '@/utils/request'

export default {
  // Face library
  // Add a face library
  modifyFaceLib(data) {
    return request({
      url: '/gtw/vision/Library/ModifyFaceLib',
      method: 'post',
      data
    })
  },
  // Query face library details
  queryFaceLibInfo(data) {
    return request({
      url: '/gtw/vision/Library/QueryFaceLibInfo',
      method: 'post',
      data
    })
  },
  // Delete a face library
  deleteFaceLib(data) {
    return request({
      url: '/gtw/vision/Library/DeleteFaceLib',
      method: 'post',
      data
    })
  },
  // List face libraries
  queryFaces(data) {
    return request({
      url: '/gtw/vision/Library/QueryFaces',
      method: 'post',
      data
    })
  },
  // Add a face
  modifyFacePicLib(data) {
    return request({
      url: '/gtw/vision/Library/ModifyFacePicLib',
      method: 'post',
      data
    })
  },
  // Delete a face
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

  // Work uniform library
  // Add a work uniform library
  modifyPersonLib(data) {
    return request({
      url: '/gtw/vision/BodyLibrary/ModifyPersonLib',
      method: 'post',
      data
    })
  },
  // Query work uniform library details
  queryPersonLibInfo(data) {
    return request({
      url: '/gtw/vision/BodyLibrary/QueryPersonLibInfo',
      method: 'post',
      data
    })
  },
  // Delete a work uniform library
  deletePersonLib(data) {
    return request({
      url: '/gtw/vision/BodyLibrary/DeletePersonLib',
      method: 'post',
      data
    })
  },
  // List work uniform libraries
  queryPersonPictures(data) {
    return request({
      url: '/gtw/vision/BodyLibrary/QueryPersonPictures',
      method: 'post',
      data
    })
  },
  // Check a work uniform photo
  detectPerson(data) {
    return request({
      url: '/gtw/vision/BodyLibrary/DetectPerson',
      method: 'post',
      data
    })
  },
  // Add a work uniform photo
  addLibPerson(data) {
    return request({
      url: '/gtw/vision/BodyLibrary/AddLibPerson',
      method: 'post',
      data
    })
  },
  // Delete a work uniform
  deleteLibPerson(data) {
    return request({
      url: '/gtw/vision/BodyLibrary/DeleteLibPerson',
      method: 'post',
      data
    })
  },
  // Capture a snapshot
  getPersonPicture(data) {
    return request({
      url: '/gtw/vision/BodyLibrary/GetPersonPicture',
      method: 'post',
      data
    })
  },

  // Item library
  // Query an item library
  queryThingsLibInfo(data) {
    return request({
      url: '/gtw/vision/ThingsLibrary/QueryThingsLibInfo',
      method: 'post',
      data
    })
  },
  // Update an item library
  modifyThingsLib(data) {
    return request({
      url: '/gtw/vision/ThingsLibrary/ModifyThingsLib',
      method: 'post',
      data
    })
  },
  // Delete an item library
  deleteThingsLib(data) {
    return request({
      url: '/gtw/vision/ThingsLibrary/DeleteThingsLib',
      method: 'post',
      data
    })
  },
  // List item libraries
  queryThingsPictures(data) {
    return request({
      url: '/gtw/vision/ThingsLibrary/QueryThingsPictures',
      method: 'post',
      data
    })
  },
  // Add an item library
  addLibThings(data) {
    return request({
      url: '/gtw/vision/ThingsLibrary/AddLibThings',
      method: 'post',
      data
    })
  },
  // Get item photos
  getThingsPicture(data) {
    return request({
      url: '/gtw/vision/ThingsLibrary/GetThingsPicture',
      method: 'post',
      data
    })
  },
  // Delete an item photo
  deleteLibThings(data) {
    return request({
      url: '/gtw/vision/ThingsLibrary/DeleteLibThings',
      method: 'post',
      data
    })
  }
}