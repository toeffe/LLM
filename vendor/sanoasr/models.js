export const CACHE = 'sanoasr-verified-models-v1';
export async function sha256(bytes) {
  return [...new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))].map(x => x.toString(16).padStart(2,'0')).join('');
}
export async function loadVerified(model, manifestURL, status = () => {}) {
  if (!/^[a-f0-9]{64}$/.test(model.sha256) || !Number.isSafeInteger(model.bytes) || model.bytes <= 0) {
    throw new Error('Model is unavailable. Install the English .rtw files and rebuild models.json.');
  }
  const url = new URL(model.url, manifestURL).href;
  let cache;
  try { cache = await caches.open(CACHE); } catch { /* Private mode/quota: verified network loading still works. */ }
  const key = new URL(url); key.searchParams.set('sha256', model.sha256);
  const verify = async response => {
    const bytes = await response.arrayBuffer();
    if (bytes.byteLength !== model.bytes || await sha256(bytes) !== model.sha256) throw new Error('Model SHA-256 verification failed');
    return bytes;
  };
  const cached = await cache?.match(key.href);
  if (cached) {
    status('Verifying cached model…');
    try { return { bytes: await verify(cached), source: 'cache' }; }
    catch { await cache.delete(key.href); }
  }
  status('Downloading model…');
  const response = await fetch(url, { cache: 'no-store' });
  if (!response.ok) throw new Error(`Model download failed: HTTP ${response.status}`);
  status('Verifying model…');
  const bytes = await verify(response);
  if (cache) {
    // Only two picker models are retained. Removing other digests bounds browser storage.
    try {
      for (const old of await cache.keys()) {
        const u = new URL(old.url); u.searchParams.delete('sha256');
        if (u.href === url && old.url !== key.href) await cache.delete(old);
      }
      await cache.put(key.href, new Response(bytes, { headers: {'Content-Type':'application/octet-stream'} }));
    } catch { status('Verified model loaded; browser cache is unavailable.'); }
  }
  return { bytes, source: 'network' };
}
