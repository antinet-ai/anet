// Runs before the application from a file of the console's own origin, since
// anet-serve's Content-Security-Policy allows no inline script (specs/0042).
(function () {
  const defaultName = 'Edge AI Hub'
  const importedDefaultNames = ['Edge Intelligence Box', 'Edge Intelligence Hub']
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
