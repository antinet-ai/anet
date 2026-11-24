import { defineConfig, loadEnv } from 'vite'
import vue from '@vitejs/plugin-vue'
import path from 'path'

export default defineConfig(({ mode }) => {
  // Load environment variables
  const env = loadEnv(mode, process.cwd())

  return {
    // anet-serve serves the built console at /console/ (specs/0042).
    base: '/console/',
    plugins: [vue()],
    resolve: {
      alias: {
        '@': path.resolve(__dirname, 'src')
      }
    },
    css: {
      preprocessorOptions: {
        scss: {
          api: 'modern-compiler'
        }
      }
    },
    build: {
      chunkSizeWarningLimit: 1500,
      rollupOptions: {
        output: {
          manualChunks(id) {
            if (id.includes('node_modules')) {
              if (id.includes('element-plus')) return 'vendor-element'
              if (id.includes('/vue')) return 'vendor-vue'
              if (id.includes('echarts')) return 'vendor-echarts'
              if (id.includes('@vue-flow')) return 'vendor-vue-flow'
              // dagre and graphlib both depend on lodash; keep all three in the same chunk to avoid circular chunk references
              if (id.includes('lodash') || id.includes('dagre') || id.includes('graphlib')) return 'vendor-lodash'
              if (id.includes('moment')) return 'vendor-moment'
              return 'vendor'
            }
          }
        }
      }
    },
    server: {
      port: 3000,
      // Development only: the service's API, its events and the media
      // aliases the console shows pictures and clips by.
      proxy: Object.fromEntries(
        ['/v1', '/event', '/web', '/camera', '/weblogo', '/audioMng', '/weblibPic'].map(prefix => [
          prefix,
          { target: env.VITE_APP_API_URL, changeOrigin: true, secure: false }
        ])
      )
    }
  }
})
