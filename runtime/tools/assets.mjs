// SPDX-License-Identifier: MIT
// node assets.mjs            writes release/assets.json from out/runtime (after build.sh pages)
// node assets.mjs --compare  compares the built files with that list
import {createHash} from 'node:crypto';
import fs from 'node:fs';
const root = new URL('../../', import.meta.url), at = name => new URL(name, root);
const built = fs.readdirSync(at('out/runtime'), {recursive: true}).filter(file => fs.statSync(at('out/runtime/' + file)).isFile()).sort().map(file => {
  const bytes = fs.readFileSync(at('out/runtime/' + file));
  return {file, size: bytes.length, sha256: createHash('sha256').update(bytes).digest('hex')};
});
if (process.argv.includes('--compare')) {
  const listed = JSON.parse(fs.readFileSync(at('release/assets.json'))).built;
  const wrong = built.filter(item => listed.find(other => other.file === item.file)?.sha256 !== item.sha256);
  wrong.push(...listed.filter(item => !built.some(other => other.file === item.file)));
  // The built size and SHA-256 too, so that a change that was meant can be copied into the list.
  for (const item of wrong) console.log(`${item.file} differs from release/assets.json` + (built.includes(item) ? `: built ${item.size} bytes, sha256 ${item.sha256}` : ', and was not built'));
  if (!wrong.length) console.log('All built files are the listed ones.');
  process.exitCode = wrong.length ? 1 : 0;
} else {
  fs.writeFileSync(at('release/assets.json'), JSON.stringify({comment: 'The files runtime/build.sh makes. None is in git. A release builds them again and stops when one differs. Written by runtime/tools/assets.mjs.', built}, null, 2) + '\n');
  console.log(built.reduce((n, item) => n + item.size, 0).toLocaleString('en') + ' bytes');
}
