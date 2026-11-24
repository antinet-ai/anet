// Vue 3 EventBus using mitt
import mitt from 'mitt'

const emitter = mitt()

// Keeps the Vue 2 style $emit and $on calls working
export default {
  $emit: emitter.emit,
  $on: emitter.on,
  $off: emitter.off
}
