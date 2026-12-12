import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Both ports can be moved, so a second checkout can run beside the first:
//   STUDIO_API_TARGET  the backend that /api is proxied to
//   STUDIO_WEB_PORT    the port this dev (or preview) server listens on
// A backend that should accept writes from a moved UI needs the matching STUDIO_UI_ORIGIN.
const target = process.env.STUDIO_API_TARGET || 'http://127.0.0.1:8788';
const port = Number(process.env.STUDIO_WEB_PORT) || 5178;
const server = { host: '127.0.0.1', port, proxy: { '/api': target, '/docs': target, '/openapi.json': target } };

export default defineConfig({ plugins: [react()], server, preview: server });
