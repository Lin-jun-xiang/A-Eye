// 一次跑完所有離線自我測試（各檔互相獨立，平行執行）： node tools/selftest/all.mjs
import { spawn } from 'child_process';
import { readdirSync } from 'fs';

const files = readdirSync('tools/selftest').filter((f) => f.endsWith('.test.mjs')).sort();
const run = (f) => new Promise((res) => {
  const p = spawn(process.execPath, ['tools/selftest/' + f]);
  let out = '';
  p.stdout.on('data', (d) => { out += d; });
  p.stderr.on('data', (d) => { out += d; });
  p.on('close', (code) => res({ f, out, code }));
});
let fail = 0;
for (const { f, out, code } of await Promise.all(files.map(run))) {
  console.log(`\n${'='.repeat(62)}\n  ${f}\n${'='.repeat(62)}\n${out.trimEnd()}`);
  if (code !== 0) { fail++; console.log(`  ⚠ ${f} 以 exit code ${code} 結束`); }
}
console.log('\n' + '='.repeat(62));
console.log(fail === 0 ? `✅ ${files.length} 個測試檔全部通過` : `❌ ${fail}/${files.length} 個測試檔失敗`);
process.exit(fail ? 1 : 0);
