import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Smoke-test config. It serves the same app as vite.config.ts, but proxies /api to the backend named in
// STUDIO_API_TARGET, so the UI can be checked against a throwaway backend while the normal dev server keeps running.
// It keeps its own dependency cache so that it never rewrites the cache the normal dev server is reading.
//
//   STUDIO_API_TARGET=http://127.0.0.1:8798 npx vite --config vite.smoke.config.ts --host 127.0.0.1 --port 5199 --strictPort
const target = process.env.STUDIO_API_TARGET || 'http://127.0.0.1:8798';

export default defineConfig({
  plugins: [react()],
  cacheDir: 'node_modules/.vite-smoke',
  server: { proxy: { '/api': target } },
  preview: { proxy: { '/api': target } },
});
