// Offline check + per-slide PNG screenshots + PDF (reveal ?print-pdf) for a reveal.js deck.
// Any non-file:// request is aborted and reported, proving the deck runs offline.
const { chromium } = require('playwright');
(async () => {
  const [deckDir, outDir] = process.argv.slice(2);
  const b = await chromium.launch();
  const ctx = await b.newContext({ viewport: { width: 1280, height: 760 } });
  const net = [];
  await ctx.route('**/*', r => { const u = r.request().url(); if (u.startsWith('file:')) return r.continue(); net.push(u); return r.abort(); });
  const p = await ctx.newPage(); const errs = []; p.on('pageerror', e => errs.push(String(e)));
  await p.goto(`file://${deckDir}/index.html`); await p.evaluate(() => window.deckReady);
  const n = await p.evaluate(() => Reveal.getTotalSlides());
  for (let i = 0; i < n; i++) {
    await p.evaluate(i => Reveal.slide(i), i); await p.waitForTimeout(i === 1 ? 2500 : 1500);
    if (i === 1) console.log('video state:', JSON.stringify(await p.evaluate(() => { const v = document.querySelector('video'); return { readyState: v.readyState, currentTime: v.currentTime, paused: v.paused, w: v.videoWidth, h: v.videoHeight }; })));
    await p.screenshot({ path: `${outDir}/slide_${i + 1}.png` }); console.log('saved slide', i + 1);
  }
  const pp = await ctx.newPage(); await pp.goto(`file://${deckDir}/index.html?print-pdf`); await pp.evaluate(() => window.deckReady); await pp.waitForTimeout(3000);
  await pp.pdf({ path: `${outDir}/deck.pdf`, printBackground: true, preferCSSPageSize: true });
  console.log('saved pdf; slides:', n, '; blocked network requests:', JSON.stringify(net), '; page errors:', JSON.stringify(errs));
  await b.close();
})();
