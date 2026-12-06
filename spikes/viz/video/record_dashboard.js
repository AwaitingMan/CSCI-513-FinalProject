// Alternative: Playwright built-in recordVideo (real-time, WebM/VP8) while the dashboard plays.
const { chromium } = require('playwright');
(async () => {
  const [html, dir] = process.argv.slice(2);
  const b = await chromium.launch();
  const ctx = await b.newContext({ viewport: { width: 1920, height: 1080 }, recordVideo: { dir, size: { width: 1920, height: 1080 } } });
  const p = await ctx.newPage(); await p.goto('file://' + html); await p.waitForFunction(() => window.dashboardReady === true);
  await p.click('#play'); await p.waitForTimeout(6000);
  const path = await p.video().path(); await ctx.close(); await b.close(); console.log('video at', path);
})();
