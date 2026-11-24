import { request } from '@/utils/request'

/**
 * @returns {Promise}
 */

const timeTemplate = {
  queryTimeTemplatePage(data) {
    return request({
      url: '/gtw/vision/schedule/Page',
      method: 'post',
      data
    })
  },
  addTimeTemplate(data) {
    return request({
      url: '/gtw/vision/schedule/Add',
      method: 'post',
      data
    })
  },
  updateTimeTemplate(data) {
    return request({
      url: '/gtw/vision/schedule/Update',
      method: 'post',
      data
    })
  },
  deleteTimeTemplate(data) {
    return request({
      url: '/gtw/vision/schedule/Delete',
      method: 'post',
      data
    })
  },
}

const system = {
  // Time settings
  queryTimeConfig(data) {
    return request({
      url: '/gtw/vision/System/QueryTime',
      method: 'post',
      data
    })
  },
  testNtpdate(data) {
    return request({
      url: '/gtw/vision/System/NTPDate',
      method: 'post',
      data
    })
  },
  modifyTime(data) {
    return request({
      url: '/gtw/vision/System/ModifyTime',
      method: 'post',
      data
    })
  },
  // Query alarm overlay settings
  queryPictureQuality(data) {
    return request({
      url: '/gtw/vision/System/QueryPictureQuality',
      method: 'post',
      data
    })
  },
  // Set alarm overlay settings
  setPictureQuality(data) {
    return request({
      url: '/gtw/vision/System/SetPictureQuality',
      method: 'post',
      data
    })
  },
  // Reset alarm overlay settings
  resetPictureQuality(data) {
    return request({
      url: '/gtw/vision/System/ResetPictureQuality',
      method: 'post',
      data
    })
  },
  // Query alarm video settings
  queryAlarmVideoDuration(data) {
    return request({
      url: '/gtw/vision/System/QueryAlarmVideoDuration',
      method: 'post',
      data
    })
  },
  // Set alarm video settings
  setAlarmVideoDuration(data) {
    return request({
      url: '/gtw/vision/System/SetAlarmVideoDuration',
      method: 'post',
      data
    })
  },
  // Reset alarm video settings
  resetAlarmVideoDuration(data) {
    return request({
      url: '/gtw/vision/System/ResetAlarmVideoDuration',
      method: 'post',
      data
    })
  },
  // Task runtime details
  queryRunningDetail(data, options = {}) {
    return request({
      url: '/gtw/vision/Task/runningDetail',
      method: 'post',
      data,
      silentError: options.silentError === true,
    })
  },
  // Download logs
  boxExportFile(data) {
    return request({
      url: '/gtw/vision/System/ExportFile',
      method: 'post',
      data,
    })
  },
  // Upgrade
  boxSystemUpgrade(data) {
    return request({
      url: '/gtw/vision/System/Upgrade',
      method: 'post',
      data,
    })
  },
  // Check /data space before an upgrade; with cleanupEventMedia=true, delete event images and videos and check again
  boxCheckUpgradeSpace(data) {
    return request({
      url: '/gtw/vision/System/CheckUpgradeSpace',
      method: 'post',
      data,
    })
  },
  // Check host status
  boxCheckDeviceStatus(data) {
    return request({
      url: '/gtw/vision/System/QueryDeviceStatus',
      method: 'post',
      data,
      // Recovery probes must fail quickly while the device is rebooting.
      timeout: 5000,
      // A reboot may invalidate the in-memory login session. Let the upgrade
      // workflow interpret that response after it has observed the device
      // offline instead of showing a generic login-expired error.
      suppressAuthRedirect: true,
    })
  },
  // Restart or restore factory settings
  boxResetSystem(data) {
    return request({
      url: '/gtw/vision/System/ResetSystem',
      method: 'post',
      data,
    })
  },
  // Get the logo
  boxGetLogo(data) {
    return request({
      url: '/gtw/vision/System/QuerySystemLogo',
      method: 'post',
      data,
    })
  },
  // Set the logo
  boxSetLogo(data) {
    return request({
      url: '/gtw/vision/System/SetSystemLogo',
      method: 'post',
      data,
    })
  },
  // Query scheduled restart settings
  boxQueryDevRestartParam(data) {
    return request({
      url: '/gtw/vision/System/QueryDevRestartParam',
      method: 'post',
      data,
    })
  },
  // Set scheduled restart settings
  boxModifyDevRestartParam(data) {
    return request({
      url: '/gtw/vision/System/ModifyDevRestartParam',
      method: 'post',
      data,
    })
  },
  // Change password
  boxModifyPassword(data) {
    return request({
      url: '/gtw/vision/login/ModifyPassword',
      method: 'post',
      data,
    })
  },
  queryModelAuthorization() {
    return request({ url: '/gtw/vision/System/QueryModelAuthorization', method: 'post', data: {} })
  },
  installModelAuthorization(data) {
    return request({ url: '/gtw/vision/System/InstallModelAuthorization', method: 'post', data })
  },

  // Network settings
  // Query network interfaces
  queryNetCard() {
    return request({
      url: '/gtw/vision/network/QueryNetCard',
      method: 'get'
    })
  },
  // Set network interfaces
  modifyNetCard(data) {
    return request({
      url: '/gtw/vision/network/ModifyNetCard',
      method: 'post',
      data,
    })
  },
  // Query DNS
  queryNetDns() {
    return request({
      url: '/gtw/vision/network/QueryNetDns',
      method: 'get',
    })
  },
  // Set DNS
  modifyNetDns(data) {
    return request({
      url: '/gtw/vision/network/ModifyNetDns',
      method: 'post',
      data,
    })
  },
  // Network quality check
  networkQualityCheck(data) {
    return request({
      url: '/gtw/vision/network/NetworkQualityCheck',
      method: 'post',
      data,
    })
  },
  // IP reachability check
  ipAccessibleCheck(data) {
    return request({
      url: '/gtw/vision/network/IpAccessibleCheck',
      method: 'post',
      data,
    })
  },
  // Query HTTP push settings
  queryHttpInterfaceParam(data) {
    return request({
      url: '/gtw/vision/System/QueryHttpInterfaceParam',
      method: 'post',
      data
    })
  },
  // Set HTTP push settings
  setHttpInterfaceParam(data) {
    return request({
      url: '/gtw/vision/System/SetHttpInterfaceParam',
      method: 'post',
      data,
    })
  },
  // Set MQTT
  setMqttAdapterParam(data) {
    return request({
      url: '/gtw/vision/System/SetMqttAdapterParam',
      method: 'post',
      data,
    })
  },
  // Query MQTT
  queryMqttAdapterParam(data) {
    return request({
      url: '/gtw/vision/System/QueryMqttAdapterParam',
      method: 'post',
      data
    })
  },
  // Get the interface documentation address
  queryDocumentUrl(data) {
    return request({
      url: '/gtw/vision/System/QueryDocumentUrl',
      method: 'post',
      data,
    })
  },
  // Change run mode settings
  modifyRunModeParam(data) {
    return request({
      url: '/gtw/vision/System/ModifyRunModeParam',
      method: 'post',
      data,
    })
  },
  // Get network mode settings
  queryIotNetworkParam(data) {
    return request({
      url: '/gtw/vision/System/QueryIotNetworkParam',
      method: 'post',
      data
    })
  },
  // Set network mode settings
  modifyIotNetworkParam(data) {
    return request({
      url: '/gtw/vision/System/ModifyIotNetworkParam',
      method: 'post',
      data,
    })
  }

}

const audio = {
  // List audio files
  queryAudioFile(data) {
    return request({
      url: '/gtw/vision/Audio/QueryAudioFile',
      method: 'post',
      data,
    })
  },
  deleteAudioFile(data) {
    return request({
      url: '/gtw/vision/Audio/DeleteAudioFile',
      method: 'post',
      data,
    })
  },
}

const sound = {
  // Import speakers
  modifyAudioDevice(data) {
    return request({
      url: '/gtw/vision/Audio/ModifyAudioDevice',
      method: 'post',
      data,
    })
  },
  // Query speakers
  queryAudioDevice(data) {
    return request({
      url: '/gtw/vision/Audio/QueryAudioDevice',
      method: 'post',
      data,
    })
  },
  // Delete speakers
  deleteAudioDevice(data) {
    return request({
      url: '/gtw/vision/Audio/DeleteAudioDevice',
      method: 'post',
      data,
    })
  },
  // Test a speaker
  testAudioDevice(data) {
    return request({
      url: '/gtw/vision/Audio/TestAudioDevice',
      method: 'post',
      data,
    })
  }
}

const strategyManagement = {
  // Orchestration actions
  boxActionList(data) {
    return request({
      url: '/gtw/vision/AlarmStrage/Storages',
      method: 'post',
      data,
    })
  },
  // Add a strategy
  boxStrategyAdd(data) {
    return request({
      url: '/gtw/vision/AlarmStrage/Add',
      method: 'post',
      data,
    })
  },
  // Update a strategy
  boxStrategyUpdate(data) {
    return request({
      url: '/gtw/vision/AlarmStrage/Update',
      method: 'post',
      data,
    })
  },
  // Delete a strategy
  boxStrategyDelete(data) {
    return request({
      url: '/gtw/vision/AlarmStrage/Delete',
      method: 'post',
      data,
    })
  },
  // List strategies
  boxQueryStrategyList(data) {
    return request({
      url: '/gtw/vision/AlarmStrage/Page',
      method: 'post',
      data,
    })
  },
  // Enable or disable a strategy
  boxStrategySwitch(data) {
    return request({
      url: '/gtw/vision/AlarmStrage/Switch',
      method: 'post',
      data,
    })
  },
}

const event = {
  // Query the vehicle attribute dictionary
  getCarDict(data) {
    return request({
      url: '/gtw/vision/System/Dict',
      method: 'post',
      data
    })
  }
}

export default {
  ...event,
  ...timeTemplate,
  ...system,
  ...audio,
  ...sound,
  ...strategyManagement,
  // Log in
  dologin(data) {
    return request({
      url: '/gtw/vision/login/dologin',
      // url: '/gtw/adm/login/doLogin',
      method: 'post',
      data
    })
  },


  boxQueryLayaReview(data) {
    return request({ url: '/gtw/vision/event/LayaReviewPage', method: 'post', data })
  },

  // Alarm records
  boxQueryEvent(data) {
    return request({
      url: '/gtw/vision/event/page',
      method: 'post',
      data
    })
  },

  // Export events
  boxExportAlarm(data) {
    return request({
      url: '/gtw/vision/event/ExportAlarm',
      method: 'post',
      data
    })
  },

  boxDeleteEvent(data) {
    return request({
      url: '/gtw/vision/event/delete',
      method: 'post',
      data,
      silentError: true
    })
  },

  getChannelList(data) {
    return request({
      url: '/gtw/vision/camera/page',
      method: 'post',
      data
    })
  },

  // System management
  // Device information
  queryDeviceInfo() {
    return request({
      url: '/gtw/vision/System/QueryDeviceInfo',
      method: 'get'
    })
  },
  // Resource usage
  queryHardwareResource() {
    return request({
      url: '/gtw/vision/System/QueryHardwareResource',
      method: 'get'
    })
  },

  // List flow-counting algorithms
  queryPassFlowList(data) {
    return request({
      url: '/gtw/vision/Algorithm/PassFlowList',
      method: 'post',
      data
    })
  },

  // Flow statistics
  queryPassengerFlowNumber(data) {
    return request({
      url: '/gtw/vision/event/QueryPassengerFlowNumber',
      method: 'post',
      data
    })
  },
}
