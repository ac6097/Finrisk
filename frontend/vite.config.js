import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

// 本机 8000 端口已被其它项目占用，开发代理默认指向 8010；
// 生产部署由 FastAPI 同源托管 dist，不经过该代理。
const apiTarget = process.env.FINRISK_API || 'http://127.0.0.1:8010'

export default defineConfig({
  plugins: [vue()],
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: apiTarget,
        changeOrigin: true
      }
    }
  },
  build: {
    outDir: 'dist',
    assetsDir: 'assets',
    chunkSizeWarningLimit: 900
  }
})

