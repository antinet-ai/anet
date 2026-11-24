<template>
  <div ref="videoContainer" class="video-container" @mouseover="handleControls('over')" @mouseleave="handleControls('leave')">
    <div class="video-stage">
      <video v-if="isShowVideo" ref="video" class="video" :style="{ objectFit: fitMode }" muted>
        Sorry, your browser doesn't support embedded videos.
      </video>
      <div v-if="isShowLoading" class="loading-spinner"></div>
      <div v-if="isShowStopPreview" class="stop-preview">
        <el-icon class="empty-camera-icon" aria-hidden="true"><VideoCamera /></el-icon>
        <span>{{ t('event.noVideoSignal') }}</span>
      </div>
      <LiveDiagnosticsPanel v-if="showDiagnostics" :channel-id="channelId" :algorithm-id="runAlgorithmId" @close="showDiagnostics = false" />
    </div>

    <div class="video-top-control">
      <div class="camera-name" :title="cameraName">{{ cameraName }}</div>
      <div class="algorithm-control">
        <span class="algorithm-label">{{ t('event.algorithmOverlay') }}{{ localeColon }}</span>
        <el-select v-model="algorithmId" popper-class="custom-select-popper2 realtime-overlay-popper" class="overlay-select" size="small" id="onboarding-overlay-select" :aria-label="t('event.algorithmOverlay')" @change="overlayAlgorithmChange">
          <el-option v-for="item in algorithmOverlayList" :label="resolveResourceAlgorithmName(item)" :value="item.algorithmId" :key="item.algorithmId"></el-option>
        </el-select>
      </div>
      <div class="player-actions">
        <button type="button" class="video-diagnostics" :class="{ 'is-active': showDiagnostics }" :title="t('event.diagnostics')" :aria-label="t('event.diagnostics')" :aria-expanded="showDiagnostics" @click.stop="showDiagnostics = !showDiagnostics">
          <svg class="diagnostics-icon" viewBox="0 0 20 20" fill="none" aria-hidden="true"><rect x="2.5" y="3.5" width="15" height="11" rx="1.5" /><path d="M5.5 10l2-2 2 1.5 2.5-3 2.5 2M7 17h6" /></svg>
          <span>{{ t('event.diagnostics') }}</span>
        </button>
        <button type="button" class="video-fit" :title="t(fitMode === 'cover' ? 'event.fitContainHint' : 'event.fitCoverHint')" :aria-label="t(fitMode === 'cover' ? 'event.fitCover' : 'event.fitContain')" @click="emit('update:fitMode', fitMode === 'cover' ? 'contain' : 'cover')">
          <svg class="fit-icon" viewBox="0 0 20 20" fill="none" aria-hidden="true"><rect x="2" y="4" width="16" height="12" rx="1.5" /><path v-if="fitMode === 'contain'" d="M5 7h10v6H5z" /><path v-else d="M6 4v3H2m12-3v3h4M6 16v-3H2m12 3v-3h4" /></svg>
          <span>{{ t(fitMode === 'cover' ? 'event.fitCover' : 'event.fitContain') }}</span>
        </button>
        <button v-if="isFullScreen !== null" type="button" class="video-icon" :title="t('event.exitFullscreen')" :aria-label="t('event.exitFullscreen')" @click="handleExitFullScreen"><el-icon><ScaleToOriginal /></el-icon></button>
        <button v-else type="button" class="video-icon" :title="t('event.fullscreen')" :aria-label="t('event.fullscreen')" @click="handleFullScreen"><el-icon><FullScreen /></el-icon></button>
        <button type="button" class="video-icon" :title="t('action.close')" :aria-label="t('action.close')" @click="stopPreview"><el-icon><Close /></el-icon></button>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, shallowRef, nextTick, watch, onBeforeUnmount, onMounted, getCurrentInstance } from 'vue'
import flvjs from 'flv.js'
import { FullScreen, ScaleToOriginal, Close, VideoCamera } from '@element-plus/icons-vue'
import { liveStreamUrl } from '@/utils/visionApi'
import LiveDiagnosticsPanel from './LiveDiagnosticsPanel.vue'
import { t, localeColon } from '@/i18n'
import { resolveResourceAlgorithmName } from '@/utils/i18nResource'

const props = defineProps({
  channelId: String,
  runAlgorithmId: String,
  cameraName: String,
  videoCodeFormat: String,
  isOverlay: Boolean,
  index: Number,
  isFullScreen: [Number, null],
  taskList: Array,
  fitMode: { type: String, default: 'contain', validator: value => ['cover', 'contain'].includes(value) }
})

const emit = defineEmits(['runAlgorithmIdChange', 'stop', 'fullScreen', 'update:fitMode'])

const { proxy } = getCurrentInstance()
const $API = proxy.$API

const deviceType = localStorage.getItem('deviceType')
const player = shallowRef(null)
const hideControl = ref(true)
const isShowStopPreview = ref(false)
const isShowVideo = ref(true)
const showDiagnostics = ref(false)
const isShowLoading = ref(false)
const restartInterval = ref(null)
const algorithmId = ref('')
const algorithmOverlayList = ref([])
const flvRetryCount = ref(0)
const flvRetryTimer = ref(null)
const chaseFrameTimer = ref(null)
const loadingFallbackTimer = ref(null)
const video = ref(null)
const videoContainer = ref(null)
let _onCanPlay = null
let _onScriptData = null
let _onError = null
let activeStreamSession = null
let pendingStreamSession = null
let latestDesiredSession = null
let streamRequestGeneration = 0
let streamSwitchQueue = Promise.resolve()
let isUnmounted = false
let playbackAttempt = null
let playbackRevision = 0

const sameStreamKey = (left, right) => {
  return Boolean(left && right) &&
    left.channelId === right.channelId &&
    left.algorithmId === right.algorithmId
}

const clearPendingSession = (session) => {
  if (pendingStreamSession === session) {
    pendingStreamSession = null
  }
}

const createPlaybackAttempt = () => {
  return {
    revision: ++playbackRevision,
    cancelled: false,
    reason: null,
    cancelHandler: null,
    cancel(reason = new Error('Video playback setup cancelled')) {
      if (this.cancelled) return
      this.cancelled = true
      this.reason = reason
      const handler = this.cancelHandler
      this.cancelHandler = null
      if (handler) handler(reason)
    }
  }
}

const createPlaybackError = (error, attempt) => {
  const playbackError = new Error(
    error?.message || `Video playback failed: ${String(error)}`
  )
  playbackError.name = error?.name || playbackError.name
  playbackError.cause = error
  playbackError.playbackSuperseded = attempt.cancelled ||
    playbackRevision !== attempt.revision
  return playbackError
}

const isPlaybackSuperseded = (error) => {
  return error?.playbackSuperseded === true
}

// A live view plays from the service's own origin for as long as its
// connection is open; closing the player ends it there (specs/0043).
const buildStreamSession = (session, stream) => {
  return {
    channelId: session.channelId,
    algorithmId: session.algorithmId,
    sourceUrl: liveStreamUrl(stream)
  }
}

const restoreParentSelection = (session) => {
  latestDesiredSession = session
  algorithmId.value = session.algorithmId || ''
  if (props.channelId === session.channelId &&
      (props.runAlgorithmId || '') === algorithmId.value) {
    return
  }
  emit('runAlgorithmIdChange', {
    channelId: session.channelId,
    runAlgorithmId: algorithmId.value,
    index: props.index
  })
}

const performLiveStreamRequest = async (session, generation, reason) => {
  if (isUnmounted || generation !== streamRequestGeneration) return
  const previousSession = activeStreamSession

  // Rebuilding the player for the same backend viewer must not call
  // ViewerCreate/ViewerDelete again; those APIs change a reference count.
  if (sameStreamKey(previousSession, session)) {
    const shouldRebuildPlayer = reason === 'timer' || reason === 'flv-retry'
    if (!shouldRebuildPlayer) {
      clearPendingSession(session)
      isShowLoading.value = false
      isShowStopPreview.value = false
      return
    }
    try {
      await playVideo(previousSession)
      if (activeStreamSession === previousSession) {
        clearPendingSession(session)
        isShowStopPreview.value = false
        return
      }
      // The viewer can be invalidated by a heartbeat failure while playback is
      // being rebuilt. Fall through and create a replacement viewer once.
      destroyVideo()
    } catch (error) {
      if (isUnmounted || generation !== streamRequestGeneration) return
      if (isPlaybackSuperseded(error)) {
        clearPendingSession(session)
        return
      }
      console.warn('[Video] Failed to rebuild the current stream player:', error)
      destroyVideo()
      if (activeStreamSession === previousSession) {
        isShowLoading.value = false
        if (reason === 'flv-retry') {
          activeStreamSession = null
          if (isUnmounted || generation !== streamRequestGeneration ||
              !sameStreamKey(latestDesiredSession, session)) return
        } else {
          clearPendingSession(session)
          if (reason === 'timer') {
            scheduleFlvPlayerRetry(previousSession)
          } else {
            isShowStopPreview.value = true
          }
          return
        }
      }
      // A concurrent heartbeat failure retired this viewer. Continue below and
      // create one replacement after that single Stop request has completed.
    }
  }

  if (isUnmounted || generation !== streamRequestGeneration) return

  isShowLoading.value = true
  isShowStopPreview.value = false
  flvRetryCount.value = 0
  let playerWasReplaced = false

  try {
    const res = await $API.boxRequestLiveStream({
      channelId: session.channelId,
      algorithmId: session.algorithmId
    })
    if (isUnmounted || generation !== streamRequestGeneration) {
      if (!isUnmounted) isShowLoading.value = false
      return
    }

    const stream = res?.resData?.stream
    if (!stream) {
      throw new Error('Live stream response is missing stream information')
    }

    const candidateSession = buildStreamSession(session, stream)
    console.log('Video preview URL ==>', candidateSession.sourceUrl, '--------')
    playerWasReplaced = true
    await playVideo(candidateSession)

    if (isUnmounted || generation !== streamRequestGeneration) {
      throw new Error('Live stream switch superseded')
    }

    activeStreamSession = candidateSession
    clearPendingSession(session)
    algorithmId.value = candidateSession.algorithmId
    isShowLoading.value = false
    isShowStopPreview.value = false
  } catch (error) {

    let playerRestored = false
    let playerRecoveryNeeded = false
    if (playerWasReplaced && !isUnmounted &&
        activeStreamSession === previousSession && previousSession) {
      try {
        await playVideo(previousSession)
        playerRestored = true
      } catch (restoreError) {
        if (isPlaybackSuperseded(restoreError)) {
          playerRestored = true
        } else {
          console.warn('[Video] Failed to restore the previous player:', restoreError)
          isShowStopPreview.value = true
          playerRecoveryNeeded = true
        }
      }
    }
    if (playerWasReplaced && !playerRestored) {
      destroyVideo()
    }
    if (playerRecoveryNeeded) {
      scheduleFlvPlayerRetry(previousSession)
    }

    if (isUnmounted || generation !== streamRequestGeneration) return

    clearPendingSession(session)
    isShowLoading.value = false
    const msgCode = error?.resMsg?.[0]?.msgCode ??
      error?.response?.data?.resMsg?.[0]?.msgCode

    if (activeStreamSession === previousSession && previousSession) {
      restoreParentSelection(previousSession)
    } else if (session.algorithmId) {
      // Only a tile without a previous live viewer needs a raw-stream fallback.
      algorithmId.value = ''
      latestDesiredSession = {
        channelId: session.channelId,
        algorithmId: ''
      }
      emit('runAlgorithmIdChange', {
        channelId: session.channelId,
        runAlgorithmId: '',
        index: props.index
      })
    } else if (msgCode === '12303' || msgCode === 12303) {
      emit('runAlgorithmIdChange', {
        channelId: '',
        runAlgorithmId: '',
        index: props.index
      })
    } else {
      isShowStopPreview.value = true
    }
  }
}

const getrequestLiveStream = (reason = 'prop-sync') => {
  const session = {
    channelId: props.channelId,
    algorithmId: props.runAlgorithmId || ''
  }
  algorithmId.value = session.algorithmId
  if (sameStreamKey(pendingStreamSession, session)) {
    return streamSwitchQueue
  }

  const currentOperationSession = pendingStreamSession || activeStreamSession || latestDesiredSession
  const supersedesPlayback = currentOperationSession &&
    !sameStreamKey(currentOperationSession, session)
  pendingStreamSession = session
  latestDesiredSession = session
  const generation = ++streamRequestGeneration
  if (supersedesPlayback && flvRetryTimer.value) {
    clearTimeout(flvRetryTimer.value)
    flvRetryTimer.value = null
    flvRetryCount.value = 0
  }
  if (playbackAttempt && supersedesPlayback) {
    playbackAttempt.cancel(new Error('Video playback setup superseded'))
  }

  streamSwitchQueue = streamSwitchQueue
    .catch(() => {})
    .then(() => performLiveStreamRequest(session, generation, reason))
  return streamSwitchQueue
}

const getRestartTime = () => {
  return Math.floor((Math.random() * (6 - 3) + 3) * 60 * 60 * 1000)
}

const scheduleFlvPlayerRetry = (session) => {
  if (activeStreamSession !== session || isUnmounted || flvRetryTimer.value) return

  if (flvRetryCount.value < 3) {
    const delay = flvRetryCount.value === 0
      ? 300
      : Math.pow(2, flvRetryCount.value) * 1000
    flvRetryCount.value++
    console.log(`FLV retry ${flvRetryCount.value}/3 in ${delay}ms`)
    flvRetryTimer.value = setTimeout(() => {
      flvRetryTimer.value = null
      if (activeStreamSession !== session || isUnmounted) return
      void playVideo(session).then(() => {
        if (activeStreamSession === session &&
            sameStreamKey(latestDesiredSession, session)) {
          isShowStopPreview.value = false
        }
      }).catch((retryError) => {
        if (isPlaybackSuperseded(retryError) || isUnmounted ||
            activeStreamSession !== session ||
            !sameStreamKey(latestDesiredSession, session)) return
        console.warn('[Video] HTTP-FLV player retry failed:', retryError)
        scheduleFlvPlayerRetry(session)
      })
    }, delay)
    return
  }

  flvRetryCount.value = 0
  flvRetryTimer.value = setTimeout(() => {
    flvRetryTimer.value = null
    if (activeStreamSession !== session || isUnmounted) return
    getrequestLiveStream('flv-retry')
  }, 5000)
}

const playVideo = async (session) => {
  if (!session) {
    throw new Error('Cannot play a stream without an active session')
  }

  destroyVideo()
  const attempt = createPlaybackAttempt()
  playbackAttempt = attempt
  isShowLoading.value = true
  isShowVideo.value = true

  try {
    await nextTick()
    if (attempt.cancelled) throw attempt.reason
    if (!video.value) {
      throw new Error('Video element was not mounted')
    }

    await playFlv(session.sourceUrl, session, attempt)
  } catch (error) {
    const playbackError = createPlaybackError(error, attempt)
    // Only the attempt that still owns the player may tear it down. A stale
    // retry can reject after a newer stream has already installed its player.
    if (playbackAttempt === attempt) {
      destroyVideo({ cancelPlaybackAttempt: false })
      isShowLoading.value = false
    }
    throw playbackError
  } finally {
    if (playbackAttempt === attempt) {
      playbackAttempt = null
    }
  }
}

const playFlv = (url, session, attempt) => {
  if (!flvjs.isSupported()) {
    proxy.$message.error(t('event.videoPreviewUnsupported'))
    throw new Error('Browser does not support HTTP-FLV playback')
  }

  if (attempt.cancelled) throw attempt.reason

  const videoEl = video.value
  if (!videoEl) {
    throw new Error('Video element not found after nextTick')
  }

  const flvPlayer = flvjs.createPlayer(
    {
      type: 'flv',
      isLive: true,
      url,
      hasAudio: false,
      hasVideo: true,
      loadStartTimeout: 10000
    },
    {
      enableStashBuffer: false,
      autoCleanupSourceBuffer: true
    }
  )
  player.value = flvPlayer
  flvPlayer.attachMediaElement(videoEl)

  return new Promise((resolve, reject) => {
    let settled = false
    let playPending = false
    let setupTimeout = null
    let onCanPlay = null
    let onScriptData = null
    let onError = null

    const finish = (error) => {
      if (settled) return
      settled = true
      if (setupTimeout) {
        clearTimeout(setupTimeout)
        if (loadingFallbackTimer.value === setupTimeout) {
          loadingFallbackTimer.value = null
        }
        setupTimeout = null
      }
      if (onCanPlay) {
        videoEl.removeEventListener('canplay', onCanPlay)
      }
      if (_onCanPlay === onCanPlay) {
        _onCanPlay = null
      }
      if (attempt.cancelHandler === onCancelled) attempt.cancelHandler = null
      if (!error) {
        resolve()
        return
      }
      reject(error instanceof Error
        ? error
        : new Error(`HTTP-FLV playback failed: ${String(error)}`))
    }
    const onCancelled = (reason) => finish(reason)

    // Resolve setup only after the media element is actually playable.
    onCanPlay = () => {
      if (playPending || settled) return
      playPending = true
      Promise.resolve(flvPlayer.play()).then(() => {
        if (settled || playbackAttempt !== attempt ||
            player.value !== flvPlayer) return
        isShowLoading.value = false
        flvRetryCount.value = 0
        finish()
      }).catch((error) => {
        if (settled || playbackAttempt !== attempt ||
            player.value !== flvPlayer) return
        finish(error)
      })
    }
    _onCanPlay = onCanPlay
    videoEl.addEventListener('canplay', onCanPlay)

    // Catch up: jump to the newest frame when latency exceeds 3s
    chaseFrameTimer.value = setInterval(() => {
      if (!videoEl.buffered.length) return
      const end = videoEl.buffered.end(0)
      const diff = end - videoEl.currentTime
      if (diff >= 3) {
        videoEl.currentTime = end
      }
    }, 3000)

    // SCRIPTDATA_ARRIVED can hide loading, but canplay remains the setup gate.
    onScriptData = () => {
      flvPlayer.off(flvjs.Events.SCRIPTDATA_ARRIVED, onScriptData)
      if (player.value !== flvPlayer) return
      isShowLoading.value = false
      if (_onScriptData === onScriptData) _onScriptData = null
    }
    _onScriptData = onScriptData
    flvPlayer.on(flvjs.Events.SCRIPTDATA_ARRIVED, onScriptData)

    onError = (error) => {
      if (!settled) {
        console.log('==========FLV ERROR ============', error)
        finish(error)
        return
      }
      if (activeStreamSession !== session || player.value !== flvPlayer) return

      console.log('==========FLV ERROR ============', error)
      scheduleFlvPlayerRetry(session)
    }
    _onError = onError
    flvPlayer.on(flvjs.Events.ERROR, onError)

    setupTimeout = setTimeout(() => {
      finish(new Error('HTTP-FLV media setup timeout'))
    }, 10000)
    loadingFallbackTimer.value = setupTimeout

    if (attempt.cancelled) return onCancelled(attempt.reason)
    attempt.cancelHandler = onCancelled
    try {
      flvPlayer.load()
    } catch (error) {
      finish(error)
    }
  })
}

const destroyVideo = ({ cancelPlaybackAttempt = true } = {}) => {
  if (playbackAttempt) {
    const attempt = playbackAttempt
    playbackAttempt = null
    if (cancelPlaybackAttempt) attempt.cancel()
  }
  if (flvRetryTimer.value) {
    clearTimeout(flvRetryTimer.value)
    flvRetryTimer.value = null
  }
  if (chaseFrameTimer.value) {
    clearInterval(chaseFrameTimer.value)
    chaseFrameTimer.value = null
  }
  if (loadingFallbackTimer.value) {
    clearTimeout(loadingFallbackTimer.value)
    loadingFallbackTimer.value = null
  }
  if (_onCanPlay) {
    const videoEl = video.value
    videoEl && videoEl.removeEventListener('canplay', _onCanPlay)
    _onCanPlay = null
  }
  if (player.value) {
    const currentPlayer = player.value
    player.value = null
    try {
      if (_onScriptData) {
        currentPlayer.off(flvjs.Events.SCRIPTDATA_ARRIVED, _onScriptData)
      }
      if (_onError) {
        currentPlayer.off(flvjs.Events.ERROR, _onError)
      }
      currentPlayer.pause()
      currentPlayer.unload()
      currentPlayer.detachMediaElement()
      currentPlayer.destroy()
    } catch (error) {
      console.warn('[Video] Failed to destroy HTTP-FLV player cleanly:', error)
    }
  }
  _onScriptData = null
  _onError = null
  isShowVideo.value = false
}

const stop = () => {
  ++streamRequestGeneration
  pendingStreamSession = null
  latestDesiredSession = null
  isShowLoading.value = false
  isShowStopPreview.value = true
  destroyVideo()
  activeStreamSession = null
}

const stopPreview = () => {
  void stop()
  emit('stop', props.index)
}

const overlayAlgorithmChange = (val) => {
  latestDesiredSession = {
    channelId: props.channelId,
    algorithmId: val || ''
  }
  emit('runAlgorithmIdChange', {
    channelId: props.channelId,
    runAlgorithmId: val,
    index: props.index
  })
}

const handleControls = (flag) => {
  hideControl.value = flag === 'leave'
}

const handleFullScreen = () => {
  emit('fullScreen', {
    index: props.index,
    isFullScreen: true
  })
}

const handleExitFullScreen = () => {
  emit('fullScreen', {
    index: props.index,
    isFullScreen: false
  })
}

watch(() => props.taskList, (taskList) => {
  const filterList = (taskList || []).filter(
    (item) => item.enableStatus == 1
  )
  algorithmOverlayList.value = [
    {
      algorithmId: '',
      algorithmName: t('common.none')
    },
    ...filterList
  ]
}, { immediate: true, deep: true })

watch(() => props.channelId, () => {
  isShowStopPreview.value = false
  getrequestLiveStream()
}, { immediate: true })

watch(() => props.runAlgorithmId, (newVal) => {
  algorithmId.value = newVal || ''
  getrequestLiveStream()
  console.log('====runAlgorithmId====', algorithmId.value)
})

onMounted(() => {
  restartInterval.value = setInterval(() => {
    getrequestLiveStream('timer')
  }, getRestartTime())
})

onBeforeUnmount(() => {
  isUnmounted = true
  if (restartInterval.value) {
    clearInterval(restartInterval.value)
    restartInterval.value = null
  }
  void stop()
})
</script>

<style lang="scss" scoped>
.video-container {
  display: flex;
  flex-direction: column;
  container-type: inline-size;
  width: 100%;
  height: 100%;
  min-width: 0;
  min-height: 0;
  position: relative;
  background: #171c24;
  box-sizing: border-box;
}

.video-stage {
  position: relative;
  flex: 1;
  min-height: 0;
  overflow: hidden;
  background: #11151c;
}

.video {
  display: block;
  width: 100%;
  height: 100%;
  object-fit: contain;
  background: #11151c;
}

.video-top-control {
  display: flex;
  flex: 0 0 auto;
  align-items: center;
  gap: 8px;
  height: 32px;
  padding: 1px 6px;
  border-top: 1px solid var(--border-color);
  background: var(--bg-white);
  box-sizing: border-box;
  color: var(--text-secondary);
  font-size: 12px;
}

.camera-name {
  flex: 1;
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  font-weight: 600;
  color: var(--text-primary);
}

.algorithm-control { display: flex; align-items: center; gap: 4px; min-width: 0; }
.algorithm-label { white-space: nowrap; }
.overlay-select { width: 116px; min-width: 0; }
.player-actions { display: flex; flex-shrink: 0; align-items: center; gap: 2px; }
.video-diagnostics {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 3px;
  height: 26px;
  padding: 0 5px;
  border: 0;
  border-radius: 4px;
  color: var(--text-secondary);
  background: transparent;
  cursor: pointer;
  font: inherit;
  white-space: nowrap;

  &:hover, &.is-active { color: var(--primary-color); background: var(--primary-soft-bg); }
  &:focus-visible { outline: 2px solid var(--primary-color); outline-offset: -2px; }
}
.diagnostics-icon { width: 16px; height: 16px; stroke: currentColor; stroke-width: 1.4; flex-shrink: 0; }
.video-fit {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 3px;
  height: 26px;
  padding: 0 5px;
  border: 0;
  border-radius: 3px;
  color: var(--text-secondary);
  background: transparent;
  cursor: pointer;
  font: inherit;
  white-space: nowrap;

  &:hover { color: var(--primary-color); background: var(--bg-primary); }
  &:focus-visible { outline: 2px solid var(--primary-color); outline-offset: -2px; }
}
.fit-icon { width: 16px; height: 16px; stroke: currentColor; stroke-width: 1.4; flex-shrink: 0; }
.video-icon {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 24px;
  height: 26px;
  padding: 0;
  border: 0;
  border-radius: 4px;
  color: var(--text-secondary);
  background: transparent;
  cursor: pointer;
  font-size: 16px;

  &:hover { color: var(--text-primary); background: var(--bg-primary); }
  &:focus-visible { outline: 2px solid var(--primary-color); outline-offset: -2px; }
}

.stop-preview {
  position: absolute;
  inset: 0;
  display: flex;
  flex-flow: column;
  align-items: center;
  justify-content: center;
  color: #a9b3c2;
  background: #171c24;
  .empty-camera-icon { margin-bottom: 10px; color: #778393; font-size: 28px; }
  span { font-size: 13px; }
}

.loading-spinner {
  position: absolute;
  top: 50%;
  left: 50%;
  width: 38px;
  height: 38px;
  margin: -19px 0 0 -19px;
  border: 3px solid #ffffff26;
  border-top-color: var(--media-accent-color, #a8a4ff);
  border-radius: 50%;
  box-sizing: border-box;
  animation: spinner-spin 1s linear infinite;
}

@keyframes spinner-spin { to { transform: rotate(360deg); } }

@container (max-width: 460px) {
  .video-top-control { gap: 6px; }
  .overlay-select { width: 94px; }
  .algorithm-label { display: none; }
}

@container (max-width: 360px) {
  .video-top-control { gap: 4px; padding-inline: 4px; }
  .overlay-select { width: 80px; }
  .video-fit { width: 24px; padding: 0; }
  .video-fit > span { display: none; }
  .video-diagnostics { width: 24px; padding: 0; }
  .video-diagnostics > span { display: none; }
}

@container (max-width: 240px) {
  .overlay-select { width: 66px; }
  .video-icon { width: 22px; }
  .player-actions { gap: 0; }
}
</style>

<style lang="scss">
.realtime-overlay-popper {
  border: 1px solid var(--border-color);
  background: var(--bg-white);
  border-radius: 6px;
  box-shadow: 0 8px 24px #20222d1a;

  .el-select-dropdown__item { color: var(--text-primary); font-size: 13px; }
  .el-select-dropdown__item.is-selected,
  .el-select-dropdown__item.selected { color: var(--primary-color); font-weight: 600; }
  .el-select-dropdown__item.is-hovering,
  .el-select-dropdown__item.hover,
  .el-select-dropdown__item:hover { background: var(--bg-primary); }
}
</style>
