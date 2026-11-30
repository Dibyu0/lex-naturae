import { defineConfig } from 'vite';

export default defineConfig({
  server: { host: '0.0.0.0', port: 5175, strictPort: true },
  preview: { host: '0.0.0.0', port: 5175, strictPort: true },
  build: { target: 'es2022', chunkSizeWarningLimit: 1500 },
  worker: { format: 'es' },
});
