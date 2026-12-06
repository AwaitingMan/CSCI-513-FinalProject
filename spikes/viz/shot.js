// usage: node shot.js <url> <outprefix> <t1,t2,...>   (seeks dashboard via window.seekTime)
const { chromium } = require('playwright');
(async () => {
  const [url, out, ts] = process.argv.slice(2);
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 1600, height: 1000 } });
  const errs = []; p.on('pageerror', e => errs.push(String(e))); p.on('console', m => { if (m.type()==='error') errs.push(m.text()); });
  await p.goto(url); await p.waitForFunction(() => window.dashboardReady === true);
  for (const t of ts.split(',')) {
    await p.evaluate(t => window.seekTime(+t), t); await p.waitForTimeout(400);
    await p.screenshot({ path: `${out}_t${t}.png`, fullPage: true }); console.log('saved', `${out}_t${t}.png`);
  }
  console.log('page errors:', JSON.stringify(errs)); await b.close();
})();
