// So that a page that was opened once also opens without the internet. The network comes first and is always asked whether a file
// has changed; only when it does not answer is the copy from the last visit used. Nothing of another site is touched.
const CACHE = 'atlas';
const key = (url) => url.split(/[?#]/)[0]; // the words after a "?" say what to show, the file is the same

addEventListener('install', () => skipWaiting());
addEventListener('fetch', (e) => {
  const { request } = e;
  if (request.method !== 'GET' || !request.url.startsWith(registration.scope)) return;
  e.respondWith(
    (async () => {
      const cache = await caches.open(CACHE);
      try {
        const answer = await fetch(request.mode === 'navigate' ? request.url : request, { cache: 'no-cache' });
        if (answer.status === 200 && !answer.redirected) e.waitUntil(cache.put(key(request.url), answer.clone()).catch(() => {})); // no room left: then not
        return answer;
      } catch (error) {
        const copy = await cache.match(key(request.url));
        if (copy) return copy;
        throw error;
      }
    })(),
  );
});
