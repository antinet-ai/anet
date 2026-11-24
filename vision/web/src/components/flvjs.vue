<template>
  <div ref="videoContainerRef" class="video-container" @mouseover="handleControls('over')" @mouseleave="handleControls('leave')">
    <video v-if="isShowVideo" ref="videoRef" class="video" muted>
      Sorry, your browser doesn't support embedded videos.
    </video>

    <div v-if="isShowLoading" class="loading-spinner"></div>

    <transition v-if="isShowVideo" name="fade">
      <div class="video-top-control" v-show="!hideControl">
        <el-icon class="icon" @click="stopPreview"><Close /></el-icon>
      </div>
    </transition>

    <transition v-if="isShowVideo" name="fade">
      <div class="video-bottom-control" v-show="!hideControl">
        <el-icon v-if="isFullScreen" class="icon" @click="handleExitFullScreen"><CopyDocument /></el-icon>
        <el-icon v-else class="icon" @click="handleFullScreen"><FullScreen /></el-icon>
      </div>
    </transition>

    <div v-if="isShowStopPreview" class="stop-preview" role="status">
      <svg class="stop-preview-icon" viewBox="0 0 72 72" fill="none" aria-hidden="true">
        <circle cx="36" cy="36" r="36" fill="var(--bg-secondary, #f3f5f8)" />
        <rect x="17" y="23" width="38" height="27" rx="5" stroke="currentColor" stroke-width="2" />
        <path d="M32 31v11m8-11v11" stroke="currentColor" stroke-width="3" stroke-linecap="round" />
      </svg>
      <p>{{ t('common.stopPreview') }}</p>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, watch, onMounted, onBeforeUnmount, getCurrentInstance } from 'vue'
import { Close, CopyDocument, FullScreen } from '@element-plus/icons-vue'
import flvjs from 'flv.js'
import { liveStreamUrl } from '@/utils/visionApi'
import { t } from '@/i18n'

const { proxy } = getCurrentInstance()

// Props
const props = defineProps({
  channelId: [String, Number],
  isOverlay: Boolean,
  taskType: [String, Number]
})

// Emits
const emit = defineEmits(['stop'])

// Refs
const videoContainerRef = ref(null)
const videoRef = ref(null)

// Reactive data
const player = ref(null)
const sourceUrl = ref('')
const hideControl = ref(true)
const isFullScreen = ref(false)
const isShowStopPreview = ref(false)
const isShowVideo = ref(true)
const chaseFrameTimer = ref(null)
const isShowLoading = ref(false)
const flvRetryCount = ref(0)
const flvRetryTimer = ref(null)
let _onCanPlay = null
let requestGeneration = 0
let isUnmounted = false

// Computed
const streamType = computed(() => {
  return props.isOverlay ? 1 : 0
})

// Watchers
watch(sourceUrl, (val, oldVal) => {
  console.log('val = ' + val + ' , oldValue = ' + oldVal)
  if (val != oldVal) {
    playVideo()
  }
})


// Methods
const dobounce = (fn) => {
  let timer = null
  return function () {
    timer && clearTimeout(timer)
    timer = setTimeout(() => {
      fn.apply(this, arguments)
    }, 100)
  }
}

const playVideo = () => {
  playFlv(sourceUrl.value)
}

const playFlv = (url) => {
  if (flvjs.isSupported()) {
    isShowLoading.value = true

    const video = videoRef.value
    // Destroy the player before switching streams
    destroyVideo()
    isShowVideo.value = true
    player.value = flvjs.createPlayer(
      {
        type: 'flv',
        isLive: true,
        url,
        hasAudio: false,
        hasVideo: true
      },
      {
        enableStashBuffer: false
      }
    )
    player.value.attachMediaElement(video)

    // Wait for media data before playing, so pause() cannot interrupt a play() that has no data yet and raise AbortError
    _onCanPlay = () => {
      video.removeEventListener('canplay', _onCanPlay)
      _onCanPlay = null
      if (player.value) {
        player.value.play()
      }
    }
    video.addEventListener('canplay', _onCanPlay)

    player.value.load()

    // Catch up: when latency exceeds 3 s, jump to the newest frame to cut playback delay
    if (chaseFrameTimer.value) {
      clearInterval(chaseFrameTimer.value)
    }
    chaseFrameTimer.value = setInterval(() => {
      if (!video.buffered.length) {
        return
      }
      let end = video.buffered.end(0)
      let diff = end - video.currentTime
      if (diff >= 3) {
        video.currentTime = end
      }
    }, 3000)

    // Hide the loading indicator after a delay once SCRIPTDATA_ARRIVED fires
    player.value.on(flvjs.Events.SCRIPTDATA_ARRIVED, () => {
      setTimeout(() => {
        isShowLoading.value = false
      }, 1000)

      player.value.off(flvjs.Events.SCRIPTDATA_ARRIVED, () => {})
    })

    // Retry with exponential backoff on FLV errors
    player.value.on(flvjs.Events.ERROR, (e) => {
      console.log('==========FLV ERROR ============', e)
      const maxRetry = 3
      if (flvRetryCount.value < maxRetry) {
        const delay = Math.pow(2, flvRetryCount.value) * 1000
        flvRetryCount.value++
        console.log(`FLV retry ${flvRetryCount.value}/${maxRetry} in ${delay}ms`)
        flvRetryTimer.value = setTimeout(() => {
          playFlv(url)
        }, delay)
      } else {
        flvRetryCount.value = 0
        setTimeout(() => {
          getrequestLiveStream()
        }, 5000)
      }
    })
  } else {
    proxy.$message.error(t('common.browserVideoUnsupported'))
  }
}

const destroyVideo = () => {
  if (chaseFrameTimer.value) {
    clearInterval(chaseFrameTimer.value)
    chaseFrameTimer.value = null
  }
  if (flvRetryTimer.value) {
    clearTimeout(flvRetryTimer.value)
    flvRetryTimer.value = null
  }
  if (_onCanPlay) {
    const video = videoRef.value
    video && video.removeEventListener('canplay', _onCanPlay)
    _onCanPlay = null
  }
  if (player.value) {
    player.value.pause()
    player.value.unload()
    player.value.detachMediaElement()
    player.value.destroy()
    player.value = null
    isShowVideo.value = false
  }
}

const stop = () => {
  requestGeneration++
  isShowLoading.value = false
  isShowStopPreview.value = true
  destroyVideo()
}

const stopPreview = () => {
  stop()
  emit('stop')
}

// Video preview: the live view lasts as long as the player's connection
// (specs/0043), so nothing is kept alive or released here.
const getrequestLiveStream = async () => {
  const generation = ++requestGeneration
  const requestedChannelId = props.channelId
  if (isUnmounted || !requestedChannelId) {
    return
  }

  try {
    const res = await proxy.$API.boxRequestLiveStream({ channelId: requestedChannelId })
    if (!res || isUnmounted || generation !== requestGeneration) {
      return
    }
    const url = liveStreamUrl(res.resData.stream)
    if (url === sourceUrl.value) {
      if (!player.value) playVideo()
      return
    }
    sourceUrl.value = url
  } catch (error) {
    console.warn('[Video] Failed to request live stream:', requestedChannelId, error)
  }
}

// Hide or show the control bar when the pointer leaves or enters the video
const handleControls = (flag) => {
  hideControl.value = flag === 'leave'
}

const handleFullScreen = () => {
  const dom = videoContainerRef.value
  if (dom.requestFullscreen) {
    dom.requestFullscreen()
  } else if (dom.mozRequestFullScreen) {
    dom.mozRequestFullScreen()
  } else if (dom.webkitRequestFullScreen) {
    dom.webkitRequestFullScreen()
  }
}

const handleExitFullScreen = () => {
  if (document.exitFullscreen) {
    document.exitFullscreen()
  } else if (document.mozCancelFullScreen) {
    document.mozCancelFullScreen()
  } else if (document.webkitCancelFullScreen) {
    document.webkitCancelFullScreen()
  }
}

const checkFullScreen = () => {
  const isFull =
    document.fullscreenElement ||
    document.mozFullScreenElement ||
    document.webkitFullscreenElement

  return !!isFull
}

// Watchers that reference functions defined above — must come after all const function declarations
// to avoid TDZ errors in the immediate callback (Vite compilation order sensitivity).

watch(() => props.channelId, () => {
  isShowStopPreview.value = false
  getrequestLiveStream()
}, { immediate: true })

watch(() => props.isOverlay, () => {
  isShowStopPreview.value = false
  getrequestLiveStream()
})

watch(() => props.taskType, () => {
  isShowStopPreview.value = false
  getrequestLiveStream()
})

// Lifecycle hooks
onMounted(() => {
  // onkeydown does not fire in full screen, so onresize is used to detect ESC leaving full screen
  window.onresize = dobounce(() => {
    isFullScreen.value = checkFullScreen()
  })
  document.onvisibilitychange = () => {
    if (!document.hidden) {
      getrequestLiveStream()
    }
  }
})

onBeforeUnmount(() => {
  isUnmounted = true
  stop()
  document.onvisibilitychange = null
})
</script>

<style lang="scss" scoped>
.video-container {
  flex: 1;
  position: relative;
  width: 100%;
  height: 100%;

  .video {
    width: 100%;
    height: 100%;
    background-color: rgb(0, 0, 0);
    object-fit: fill;
  }

  .video-top-control,
  .video-bottom-control {
    position: absolute;
    width: 100%;
    height: 30px;
    left: 0;
    background-color: rgba(43, 51, 63, 0.7);
    display: flex;
    align-items: center;
    justify-content: flex-end;

    .icon {
      font-size: 16px;
      color: #fff;
      margin-right: 20px;
    }
  }

  .video-top-control {
    top: 0;
  }

  .video-bottom-control {
    bottom: 0;
  }
}

/* Control bar hide animation */
.fade-enter-active {
  transition: all 0.1s;
}
.fade-leave-active {
  transition: all 1s;
}
.fade-enter,
.fade-leave-to {
  visibility: hidden;
  opacity: 0;
}

.stop-preview {
  position: absolute;
  inset: 0;
  z-index: 2;
  background: var(--bg-white, #fff);
  display: flex;
  flex-flow: column;
  justify-content: center;
  align-items: center;

  .stop-preview-icon {
    width: min(72px, 35%);
    height: 72px;
    max-height: calc(100% - 48px);
    color: var(--text-secondary, #667085);
  }
  p {
    margin: 0 0;
    color: var(--theme-accent, #3598ff);
    font-size: 14px;
    letter-spacing: 2px;
    margin-top: 10px;
  }
}

$primary-background-color: #2b333f !default;
$primary-background-transparency: 0.7 !default;
$secondary-background-color: #2b333f !default;
$secondary-background-transparency: 0.5 !default;

.loading-spinner {
  position: absolute;
  top: 50%;
  left: 50%;
  margin: -25px 0 0 -25px;
  opacity: 0.85;
  text-align: left;
  border: 6px solid
    rgba($primary-background-color, $primary-background-transparency);
  box-sizing: border-box;
  background-clip: padding-box;
  width: 50px;
  height: 50px;
  border-radius: 25px;
  visibility: hidden;
  animation: spinner-show 0s linear 0.3s forwards;
}

.loading-spinner:before,
.loading-spinner:after {
  content: '';
  position: absolute;
  margin: -6px;
  box-sizing: inherit;
  width: inherit;
  height: inherit;
  border-radius: inherit;
  // Keep 100% opacity so they don't show through each other
  opacity: 1;
  border: inherit;
  border-color: transparent;
  border-top-color: white;
  animation: spinner-spin 1.1s cubic-bezier(0.6, 0.2, 0, 0.8) infinite,
    spinner-fade 1.1s linear infinite;
}

@keyframes spinner-show {
  to {
    visibility: visible;
  }
}

@keyframes spinner-spin {
  100% {
    transform: rotate(360deg);
  }
}

@keyframes spinner-fade {
  0% {
    border-top-color: $secondary-background-color;
  }
  20% {
    border-top-color: $secondary-background-color;
  }
  35% {
    border-top-color: white;
  }
  60% {
    border-top-color: $secondary-background-color;
  }
  100% {
    border-top-color: $secondary-background-color;
  }
}
</style>
