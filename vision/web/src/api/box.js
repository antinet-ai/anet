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
  // 时间设置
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
  // 告警叠加参数查询
  queryPictureQuality(data) {
    return request({
      url: '/gtw/vision/System/QueryPictureQuality',
      method: 'post',
      data
    })
  },
  // 告警叠加参数设置
  setPictureQuality(data) {
    return request({
      url: '/gtw/vision/System/SetPictureQuality',
      method: 'post',
      data
    })
  },
  // 重置告警叠加参数
  resetPictureQuality(data) {
    return request({
      url: '/gtw/vision/System/ResetPictureQuality',
      method: 'post',
      data
    })
  },
  // 告警视频参数查询
  queryAlarmVideoDuration(data) {
    return request({
      url: '/gtw/vision/System/QueryAlarmVideoDuration',
      method: 'post',
      data
    })
  },
  // 告警视频参数设置
  setAlarmVideoDuration(data) {
    return request({
      url: '/gtw/vision/System/SetAlarmVideoDuration',
      method: 'post',
      data
    })
  },
  // 重置告警视频参数
  resetAlarmVideoDuration(data) {
    return request({
      url: '/gtw/vision/System/ResetAlarmVideoDuration',
      method: 'post',
      data
    })
  },
  // 任务运行详情
  queryRunningDetail(data, options = {}) {
    return request({
      url: '/gtw/vision/Task/runningDetail',
      method: 'post',
      data,
      silentError: options.silentError === true,
    })
  },
  // 日志下载
  boxExportFile(data) {
    return request({
      url: '/gtw/vision/System/ExportFile',
      method: 'post',
      data,
    })
  },
  // 升级
  boxSystemUpgrade(data) {
    return request({
      url: '/gtw/vision/System/Upgrade',
      method: 'post',
      data,
    })
  },
  // 升级前检查 /data 空间；cleanupEventMedia=true 时清理事件图片和视频后复检
  boxCheckUpgradeSpace(data) {
    return request({
      url: '/gtw/vision/System/CheckUpgradeSpace',
      method: 'post',
      data,
    })
  },
  // 检测主机状态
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
  // 重启，恢复出厂设置
  boxResetSystem(data) {
    return request({
      url: '/gtw/vision/System/ResetSystem',
      method: 'post',
      data,
    })
  },
  // 获取logo
  boxGetLogo(data) {
    return request({
      url: '/gtw/vision/System/QuerySystemLogo',
      method: 'post',
      data,
    })
  },
  // 设置logo
  boxSetLogo(data) {
    return request({
      url: '/gtw/vision/System/SetSystemLogo',
      method: 'post',
      data,
    })
  },
  // 备定时重启参数查询
  boxQueryDevRestartParam(data) {
    return request({
      url: '/gtw/vision/System/QueryDevRestartParam',
      method: 'post',
      data,
    })
  },
  // 设备定时重启参数设置
  boxModifyDevRestartParam(data) {
    return request({
      url: '/gtw/vision/System/ModifyDevRestartParam',
      method: 'post',
      data,
    })
  },
  // 修改密码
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

  // 网络设置
  // 网卡查询
  queryNetCard() {
    return request({
      url: '/gtw/vision/network/QueryNetCard',
      method: 'get'
    })
  },
  // 网卡设置
  modifyNetCard(data) {
    return request({
      url: '/gtw/vision/network/ModifyNetCard',
      method: 'post',
      data,
    })
  },
  // DNS查询
  queryNetDns() {
    return request({
      url: '/gtw/vision/network/QueryNetDns',
      method: 'get',
    })
  },
  // DNS设置
  modifyNetDns(data) {
    return request({
      url: '/gtw/vision/network/ModifyNetDns',
      method: 'post',
      data,
    })
  },
  // 网络质量检测
  networkQualityCheck(data) {
    return request({
      url: '/gtw/vision/network/NetworkQualityCheck',
      method: 'post',
      data,
    })
  },
  // IP可达检测
  ipAccessibleCheck(data) {
    return request({
      url: '/gtw/vision/network/IpAccessibleCheck',
      method: 'post',
      data,
    })
  },
  // 查询http接口参数
  queryHttpInterfaceParam(data) {
    return request({
      url: '/gtw/vision/System/QueryHttpInterfaceParam',
      method: 'post',
      data
    })
  },
  // 设置http接口参数
  setHttpInterfaceParam(data) {
    return request({
      url: '/gtw/vision/System/SetHttpInterfaceParam',
      method: 'post',
      data,
    })
  },
  // 设置MQTT
  setMqttAdapterParam(data) {
    return request({
      url: '/gtw/vision/System/SetMqttAdapterParam',
      method: 'post',
      data,
    })
  },
  // 查询MQTT
  queryMqttAdapterParam(data) {
    return request({
      url: '/gtw/vision/System/QueryMqttAdapterParam',
      method: 'post',
      data
    })
  },
  // 获取接口文档地址
  queryDocumentUrl(data) {
    return request({
      url: '/gtw/vision/System/QueryDocumentUrl',
      method: 'post',
      data,
    })
  },
  // 运行模式参数修改
  modifyRunModeParam(data) {
    return request({
      url: '/gtw/vision/System/ModifyRunModeParam',
      method: 'post',
      data,
    })
  },
  // 联网模式参数获取
  queryIotNetworkParam(data) {
    return request({
      url: '/gtw/vision/System/QueryIotNetworkParam',
      method: 'post',
      data
    })
  },
  // 联网模式参数设置
  modifyIotNetworkParam(data) {
    return request({
      url: '/gtw/vision/System/ModifyIotNetworkParam',
      method: 'post',
      data,
    })
  }

}

const audio = {
  // 查询音频文件列表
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
  //  音柱导入
  modifyAudioDevice(data) {
    return request({
      url: '/gtw/vision/Audio/ModifyAudioDevice',
      method: 'post',
      data,
    })
  },
  // 音柱查询
  queryAudioDevice(data) {
    return request({
      url: '/gtw/vision/Audio/QueryAudioDevice',
      method: 'post',
      data,
    })
  },
  // 音柱删除
  deleteAudioDevice(data) {
    return request({
      url: '/gtw/vision/Audio/DeleteAudioDevice',
      method: 'post',
      data,
    })
  },
  // 音柱测试
  testAudioDevice(data) {
    return request({
      url: '/gtw/vision/Audio/TestAudioDevice',
      method: 'post',
      data,
    })
  }
}

const strategyManagement = {
  // 编排动作
  boxActionList(data) {
    return request({
      url: '/gtw/vision/AlarmStrage/Storages',
      method: 'post',
      data,
    })
  },
  //  添加策略
  boxStrategyAdd(data) {
    return request({
      url: '/gtw/vision/AlarmStrage/Add',
      method: 'post',
      data,
    })
  },
  // 更新策略
  boxStrategyUpdate(data) {
    return request({
      url: '/gtw/vision/AlarmStrage/Update',
      method: 'post',
      data,
    })
  },
  // 删除策略
  boxStrategyDelete(data) {
    return request({
      url: '/gtw/vision/AlarmStrage/Delete',
      method: 'post',
      data,
    })
  },
  //查询策略列表
  boxQueryStrategyList(data) {
    return request({
      url: '/gtw/vision/AlarmStrage/Page',
      method: 'post',
      data,
    })
  },
  // 策略开关
  boxStrategySwitch(data) {
    return request({
      url: '/gtw/vision/AlarmStrage/Switch',
      method: 'post',
      data,
    })
  },
}

const event = {
  // 查询车辆属性字典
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
  // 登录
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

  // 告警记录
  boxQueryEvent(data) {
    return request({
      url: '/gtw/vision/event/page',
      method: 'post',
      data
    })
  },

  // 事件导出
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

  // 系统管理
  // 设备信息
  queryDeviceInfo() {
    return request({
      url: '/gtw/vision/System/QueryDeviceInfo',
      method: 'get'
    })
  },
  // 资源消耗
  queryHardwareResource() {
    return request({
      url: '/gtw/vision/System/QueryHardwareResource',
      method: 'get'
    })
  },

  // 流量算法列表查询
  queryPassFlowList(data) {
    return request({
      url: '/gtw/vision/Algorithm/PassFlowList',
      method: 'post',
      data
    })
  },

  // 流量统计
  queryPassengerFlowNumber(data) {
    return request({
      url: '/gtw/vision/event/QueryPassengerFlowNumber',
      method: 'post',
      data
    })
  },
}
