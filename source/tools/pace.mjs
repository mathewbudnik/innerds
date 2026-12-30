// How long the explorer takes to draw a frame, tap a part and get ready, on a phone-sized screen with the processor slowed.
//   node tools/pace.mjs <url> [slowdown, default 4] [query;query;...]
import { chromium } from 'playwright-core';
const [url, slow = '4', views = ''] = process.argv.slice(2);
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'] });
for (const view of views.split(';')) {
  const page = await browser.newPage({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2 });
  const cdp = await page.context().newCDPSession(page);
  await cdp.send('Emulation.setCPUThrottlingRate', { rate: Number(slow) });
  const t0 = Date.now();
  await page.goto(`${url}${url.includes('?') ? '&' : '?'}still&${view}`);
  await page.waitForFunction(() => window.__explorer?.state().settled, null, { timeout: 90000 });
  const ready = Date.now() - t0;
  const r = await page.evaluate(async () => {
    const { three, state, select, screenOf, partAt } = window.__explorer;
    const { renderer, scene, camera, controls } = three;
    const draws = [];
    for (let i = 0; i < 40; i++) {
      const t = performance.now();
      renderer.render(scene, camera);
      draws.push(performance.now() - t);
      await new Promise(requestAnimationFrame);
    }
    draws.sort((a, b) => a - b);
    const calls = renderer.info.render.calls;
    const gaps = [];
    controls.autoRotate = true;
    let last = performance.now();
    for (let i = 0; i < 60; i++) {
      await new Promise(requestAnimationFrame);
      const now = performance.now();
      gaps.push(now - last);
      last = now;
    }
    controls.autoRotate = false;
    gaps.sort((a, b) => a - b);
    const t1 = performance.now();
    const hit = partAt(195, 330);
    const t2 = performance.now();
    partAt(195, 335);
    const t3 = performance.now();
    if (hit) select(hit);
    const t4 = performance.now();
    const gl = renderer.getContext();
    const info = gl.getExtension('WEBGL_debug_renderer_info');
    return { calls, triangles: renderer.info.render.triangles, draw: draws[20].toFixed(1), frame: gaps[30].toFixed(1), slowFrame: gaps[56].toFixed(1), firstTap: (t2 - t1).toFixed(0), nextTap: (t3 - t2).toFixed(1), choose: (t4 - t3).toFixed(0), hit, gpu: info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : '' };
  });
  await page.waitForFunction(() => window.__explorer.state().settled, null, { timeout: 60000 });
  console.log(view || 'home', JSON.stringify({ ready, ...r }));
  await page.close();
}
await browser.close();
