import { defineConfig, loadEnv } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig(({ mode }) => {
  const { STUDIO_API_ORIGIN = 'http://127.0.0.1:8788' } = loadEnv(mode, '.', 'STUDIO_');
  const proxy = { '/api': STUDIO_API_ORIGIN, '/docs': STUDIO_API_ORIGIN, '/openapi.json': STUDIO_API_ORIGIN };
  return { plugins: [react()], server: { proxy }, preview: { proxy } };
});
