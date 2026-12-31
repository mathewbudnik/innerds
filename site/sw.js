// So that a page that was opened once also opens without the internet. The network comes first and is always asked whether a file
// has changed; only when it does not answer are the copies of an earlier visit used. Nothing of another site is touched.
//
// The files of a page belong together: its code, its manifest, its model, the lists. So each visit puts its copies in a store of its own,
// which counts, and takes the place of the store of the visit before, only once the page says that all of it has come (offline.js).
// A visit broken off halfway, or a visit to another page, leaves the copies of this page as they were: all of one version.
const CACHE = 'atlas'; // the fonts and the light; and whatever came without this worker, as at the first visit
const HANGS = 3000; // ms without an answer: then the network is there in name only
const ALONE = /\/vendor\/(fonts\/|.*\.hdr$)/; // large, and no other file has to match them: the copy at once, and a newer one next time
const MODEL = /\/(manifest\.json|[^/]+\.glb)$/;
const key = (url) => url.split(/[?#]/)[0]; // the words after a "?" say what to show, the file is the same
const folder = (url) => key(url).replace(/[^/]*$/, '');
const storeOf = (page, id) => `${CACHE} ${page} ${id}`; // of one visit to a page
const waiting = (url) => `${url}?waiting`; // so the page itself is called in there until all the rest has come, and the manifest of a model inside it until that model has

// Where a page, or the manifest of a model opened inside another page, had to come from the copies, the files after it do so too.
const old = new Set(); // the id of a visit, or that and the folder of a model
const puts = new Map(); // of each visit: the copies being written

/** The store of a whole visit that holds all these files: of a visit to this page, else to another one, else the first of all. */
const storeWith = async (page, files) => {
  const rank = (name) => (name.startsWith(storeOf(page, '')) ? 0 : name === CACHE ? 2 : 1);
  for (const name of (await caches.keys()).filter((name) => name.startsWith(CACHE)).sort((a, b) => rank(a) - rank(b))) {
    const store = await caches.open(name);
    const has = await Promise.all([...(name === CACHE ? [] : [name.split(' ')[1]]), ...files].map((file) => store.match(file)));
    if (has.every(Boolean)) return store;
  }
};
/** Has nothing changed between two visits, in what both have? Then the copies of one may fill the gaps of the other. */
const same = async (a, b) => {
  const mark = async (answer) => answer.headers.get('etag') ?? answer.text();
  for (const { url } of await a.keys()) {
    const [one, other] = [await a.match(url), await b.match(key(url))];
    if (one && other && (await mark(one)) !== (await mark(other))) return false;
  }
  return true;
};

const OFFLINE = `<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>No internet: Innerds</title>
<style>body{margin:0;min-height:100vh;box-sizing:border-box;padding:24px;display:grid;align-content:center;justify-content:center;background:#121214;color:#f2f2f3;font:17px/1.5 Chivo,system-ui,sans-serif}p{margin:0 0 16px;max-width:24em}a{display:inline-block;padding:12px 24px 12px 0;color:#7fbad9}</style>
<main><p>No internet. This page has not been opened on this computer before, so there is no copy of it here.</p><a href="">Try again</a><a href="${registration.scope}">Home</a></main></html>`;

addEventListener('install', () => skipWaiting());
addEventListener('fetch', (e) => {
  if (e.request.method === 'GET' && e.request.url.startsWith(registration.scope)) e.respondWith(answer(e));
});
addEventListener('message', (e) => e.waitUntil(whole(e.source)));

/** What has waited takes its place. */
const release = async (store, url) => {
  const got = await store.match(waiting(url));
  if (!got) return;
  await store.put(url, got);
  await store.delete(waiting(url));
};

async function answer(e) {
  const { request } = e;
  const url = key(request.url);
  const goes = request.mode === 'navigate';
  const id = goes ? e.resultingClientId : e.clientId;
  const page = goes ? url : key((await clients.get(id))?.url ?? '');
  const inner = !goes && MODEL.test(url) && folder(url) !== folder(page); // of a model opened inside this page
  const first = goes || (inner && url.endsWith('/manifest.json'));
  const stop = new AbortController();
  const ask = () => fetch(goes ? request.url : request, { cache: 'no-cache', signal: stop.signal });
  const keep = (store, name, got) => {
    const put = store.put(name, got.clone()).then(() => inner && !first && release(store, `${folder(url)}manifest.json`));
    puts.set(id, [...(puts.get(id) ?? []), put]);
    e.waitUntil(put.catch(() => {})); // no room left: then not
  };
  if (ALONE.test(url)) {
    const copy = await caches.match(url);
    const asked = ask().then(async (got) => {
      if (got.status === 200) keep(await caches.open(CACHE), url, got);
      return got;
    });
    if (copy) e.waitUntil(asked.catch(() => {}));
    return copy ?? asked;
  }

  const mine = !goes && (await caches.has(storeOf(page, id))) ? await caches.open(storeOf(page, id)) : null;
  const copies = () => storeWith(page, inner ? [`${folder(url)}manifest.json`, `${folder(url)}model.glb`] : [page]);
  let from = null;
  let copy = null;
  if (first || old.has(id) || old.has(`${id} ${folder(url)}`)) {
    from = await copies();
    copy = await from?.match(url);
    if (copy && (!first || old.has(id))) return copy;
    // An address without its last slash leads to a folder. Known already, that needs no asking.
    if (goes && !copy && !url.endsWith('/') && (await storeWith(`${url}/`, [`${url}/`]))) return Response.redirect(`${url}/${new URL(request.url).search}`);
  }
  let got;
  const asked = ask();
  try {
    got = await (copy ? Promise.race([asked, new Promise((_, no) => setTimeout(no, HANGS))]) : asked); // the files after the first are waited for: the copies may be of another version
  } catch (error) {
    asked.catch(() => {});
    stop.abort(); // a question that hangs would stand in the way of the next
    if (copy) {
      old.add(goes ? id : `${id} ${folder(url)}`);
      return copy;
    }
    const again = await mine?.match(url);
    if (again) return again;
    from ??= await copies();
    copy = await from?.match(url);
    if (copy && (!mine || (await same(mine, from)))) {
      if (mine) keep(mine, url, copy); // so that this visit is whole all the same
      return copy;
    }
    if (goes) return new Response(OFFLINE, { status: 503, headers: { 'content-type': 'text/html; charset=utf-8' } });
    throw error;
  }
  if (goes && got.redirected) return Response.redirect(got.url); // browsers refuse a page that has been led elsewhere on the way
  if (got.status !== 200 || got.redirected) return got;
  const store = mine ?? (await caches.open(goes && id ? storeOf(page, id) : CACHE).catch(() => null));
  if (store) keep(store, first && (id || !goes) ? waiting(url) : url, got);
  if (goes) e.waitUntil(tidy(id));
  return got;
}

/** All of a visit has come: from now on its copies are those of the page. */
async function whole({ id, url }) {
  const page = key(url);
  const name = storeOf(page, id);
  if (!(await caches.has(name))) return;
  const store = await caches.open(name);
  const put = await Promise.allSettled(puts.get(id) ?? []);
  puts.delete(id);
  if (!(await store.match(waiting(page)))) return;
  if (put.some((p) => p.status === 'rejected')) return caches.delete(name); // no room for all of it: the copies of before stay
  const before = [];
  const here = new Set((await store.keys()).filter(({ url }) => url === key(url)).map(({ url }) => folder(url)));
  for (const other of await caches.keys()) {
    // The models looked into at an earlier visit stay, each with its manifest.
    const from = other !== name && other.startsWith(storeOf(page, '')) && (await caches.open(other));
    if (!from || !(await from.match(page))) continue; // or it is on its way, in another tab
    before.push(other);
    for (const { url } of await from.keys()) if (MODEL.test(url) && !here.has(folder(url))) await store.put(url, await from.match(url));
  }
  await release(store, page);
  for (const other of before) await caches.delete(other);
  const early = await caches.open(CACHE);
  if (folder(page) !== registration.scope) for (const { url } of await early.keys()) if (folder(url) === folder(page)) await early.delete(url);
}

/** The stores of visits that ended before all had come are thrown away. */
async function tidy(now) {
  for (const name of await caches.keys()) {
    const [, page, id] = name.split(' ');
    if (!id || id === now || (await clients.get(id))) continue;
    if (!(await (await caches.open(name)).match(page))) await caches.delete(name);
  }
}
