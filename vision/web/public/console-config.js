// Runs before the application from a file of the console's own origin, since
// anet-serve's Content-Security-Policy allows no inline script (specs/0042).
(function () {
  const locale = localStorage.getItem('anet_vision.locale') || 'zh-CN'
  const defaultName = locale === 'en-US' ? 'Edge Intelligence Hub' : '边缘智能中枢'
  const importedDefaultNames = ['智能终端管理平台', '智能终端管理系统', '智能盒子', '边缘智能中枢']
  const normalizePlatformName = name =>
    !name || importedDefaultNames.includes(name) ? defaultName : name
  const platformName = normalizePlatformName(localStorage.getItem('platformName'))
  document.title = platformName
  window.globalConfig = {
    platformName,
    copyRight: '© 2026 All Rights Reserved'
  }
  window.getGlobalConfig = function () {
    return window.globalConfig
  }
})()
