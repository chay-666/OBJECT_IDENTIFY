import localtunnel from 'localtunnel';

async function startTunnel() {
  try {
    const tunnel = await localtunnel({ port: 2020 });
    console.log(`[MOBILE HTTPS] Live Tunnel URL: ${tunnel.url}`);

    tunnel.on('close', () => {
      console.log('[MOBILE HTTPS] Tunnel closed.');
    });
    tunnel.on('error', (err) => {
      console.error('[MOBILE HTTPS ERROR]', err);
    });
  } catch (err) {
    console.error('[MOBILE HTTPS ERROR] Could not open tunnel:', err.message);
  }
}

startTunnel();
