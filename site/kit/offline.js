// Lets the atlas be installed and opened without the internet: starts sw.js. What the first visit has loaded before that worker
// was there is put aside from here, and at each visit what may be opened without the internet before it ever was with it: the home
// page, where the installed atlas starts, and from a page with a model on, the lists its search, its quiz and its sports need. Once all
// of that has come and the model stands, sw.js is told: from then on it uses the copies of this visit. Not on localhost, where the atlas is made.
//
// The atlas has moved: from its first address each page leads on to the same place at the new one. Not by a rule of the host, because sw.js
// cannot follow one to another site, and would show whoever has been here before the copies of that visit for good.
import { SITE } from './atlas.js';

if (location.hostname === 'innerds.pages.dev') {
  location.replace(SITE + location.pathname.slice(1) + location.search + location.hash);
} else if (navigator.serviceWorker && isSecureContext && location.hostname !== 'localhost') {
  navigator.serviceWorker.register(new URL('../sw.js', import.meta.url)).catch(() => {}); // the atlas works without it
  const site = new URL('../', import.meta.url).href;
  const ahead = ['', 'kit/home.css', ...'brain ear eye heart kidney knee liver lungs pancreas stomach'.split(' ').map((organ) => `home/${organ}.webp`), ...(document.querySelector('.ex') ? ['search.json', 'study.json', 'quiz.json', 'quizfacts.json', 'sports.json'] : [])].map((file) => site + file);
  if (navigator.serviceWorker.controller) {
    const model = document.querySelector('.ex');
    const stands = new Promise((done) => {
      const look = () => (!model || 'ready' in model.dataset) && done();
      if (model) new MutationObserver(look).observe(model, { attributes: true });
      look();
    });
    addEventListener('load', () => Promise.all([stands, ...ahead.map((url) => fetch(url, { priority: 'low' }))]).then(() => navigator.serviceWorker.controller.postMessage('whole'), () => {}));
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
