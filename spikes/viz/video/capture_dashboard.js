// Deterministic capture: seek dashboard to each frame time, screenshot (PNG), pipe into ffmpeg -> H.264.
// usage: node capture_dashboard.js <dashboard.html> <out.mp4> <t0> <t1> <seconds>
const { chromium } = require('playwright'); const { spawn } = require('child_process');
(async () => {
  const [html, out, t0, t1, secs] = process.argv.slice(2); const FPS = 30, n = Math.round(secs * FPS);
  const ff = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(FPS), '-c:v', 'png', '-i', '-',
    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', '-r', String(FPS), out], { stdio: ['pipe', 'inherit', 'inherit'] });
  const b = await chromium.launch(); const p = await b.newPage({ viewport: { width: 1920, height: 1080 } });
  await p.goto('file://' + html); await p.waitForFunction(() => window.dashboardReady === true);
  await p.addStyleTag({ content: '#map{height:900px!important} #cov{height:300px!important} #rob{height:420px!important}' });
  await p.evaluate(() => window.dispatchEvent(new Event('resize'))); await p.waitForTimeout(300);
  const st = Date.now();
  for (let f = 0; f < n; f++) {
    const t = +t0 + (t1 - t0) * f / (n - 1);
    await p.evaluate(t => window.seekTime(t), t);
    const buf = await p.screenshot({ type: 'png' });
    if (!ff.stdin.write(buf)) await new Promise(r => ff.stdin.once('drain', r));
  }
  ff.stdin.end(); await new Promise(r => ff.on('close', r)); await b.close();
  console.log(`wrote ${out}: ${n} frames in ${((Date.now() - st) / 1000).toFixed(1)}s`);
})();
