// Lets the atlas be installed and opened without the internet: starts sw.js. What the first visit has loaded before that worker
// was there is put aside from here, and at each visit what may be opened without the internet before it ever was with it: the home
// page, where the installed atlas starts, the page behind Explore, the quiz and the sports. Not on localhost, where the atlas is made.
if (navigator.serviceWorker && isSecureContext && location.hostname !== 'localhost') {
  navigator.serviceWorker.register(new URL('../sw.js', import.meta.url)).catch(() => {}); // the atlas works without it
  const site = new URL('../', import.meta.url).href;
  const ahead = ['', 'kit/home.css', ...'brain ear heart kidney knee liver lungs pancreas stomach'.split(' ').map((organ) => `home/${organ}.webp`), 'body/', 'study.json', 'quiz.json', 'quizfacts.json', 'sports.json'].map((file) => site + file);
  if (navigator.serviceWorker.controller) {
    addEventListener('load', () => ahead.forEach((url) => fetch(url, { priority: 'low' }).catch(() => {}))); // sw.js keeps them
  } else {
    const kept = new Set(); // fetching one again is itself reported as loaded
    const keep = async (urls) => {
      const cache = await caches.open('atlas');
      for (const url of urls.map((u) => u.split(/[?#]/)[0])) {
        if (!url.startsWith(site) || kept.has(url)) continue;
        kept.add(url);
        await cache.add(url).catch(() => {}); // comes out of the browser's own store
      }
    };
    addEventListener('load', () => {
      keep([location.href, ...ahead]);
      new PerformanceObserver((list) => keep(list.getEntries().map((e) => e.name))).observe({ type: 'resource', buffered: true });
    });
  }
}
