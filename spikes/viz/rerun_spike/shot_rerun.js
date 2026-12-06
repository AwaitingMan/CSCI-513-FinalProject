const { chromium } = require('playwright');
(async () => {
  const [url, out, wait] = process.argv.slice(2);
  const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
  const p = await b.newPage({ viewport: { width: 1600, height: 1000 } });
  const logs = []; p.on('console', m => logs.push(m.type() + ': ' + m.text().slice(0, 200))); p.on('pageerror', e => logs.push('pageerror: ' + e));
  const failed = []; p.on('requestfailed', r => failed.push(r.url().slice(0, 100)));
  await p.goto(url); await p.waitForTimeout(+(wait || 15000));
  await p.screenshot({ path: out }); console.log('saved', out);
  console.log(logs.filter(l => /error|warn|webgl|webgpu|wgpu/i.test(l)).slice(0, 15).join('\n'));
  console.log('failed requests:', failed.join(', '));
  await b.close();
})();
