import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// The dashboard calls same-origin paths like `/api/patients`, and Vite proxies
// them to the FastAPI server on :8000. Two reasons this beats hardcoding
// http://localhost:8000 in the client:
//   1. No CORS preflight at all in development (same origin from the browser's
//      point of view), so the app works even if CORS_ORIGINS is locked down.
//   2. In production you point a real reverse proxy at /api and the client
//      code needs no change.
// Override the backend location with VITE_API_TARGET if it isn't on :8000.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    strictPort: false,
    proxy: {
      '/api': {
        target: process.env.VITE_API_TARGET || 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
      '/health': {
        target: process.env.VITE_API_TARGET || 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
  },
})
