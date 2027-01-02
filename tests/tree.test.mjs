// SPDX-License-Identifier: MIT
// node --test tests/tree.test.mjs: what may be in git, and whether the lists agree. Needs no build.
import test from 'node:test';
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import {fileURLToPath} from 'node:url';
const root = new URL('..', import.meta.url), at = name => new URL(name, root);
const files = execFileSync('git', ['ls-files', '-z'], {cwd: root}).toString().split('\0').filter(Boolean);
const {sources} = JSON.parse(fs.readFileSync(at('runtime/sources.json')));
const {components, sources: own} = JSON.parse(fs.readFileSync(at('release/components.json')));
// The MIT text of a release is this repository's own LICENSE.
const place = name => name === 'MIT.txt' ? 'LICENSE' : 'licences/' + name;

test('git holds only small text files, and no credentials', () => {
  assert.ok(files.length > 20);
  for (const name of files) {
    const bytes = fs.readFileSync(at(name));
    assert.ok(!bytes.includes(0), name + ' is not text');
    assert.ok(bytes.length < 200000, name + ' is too big');
    assert.doesNotMatch(name, /\.(wasm|so|gz|xz|bz2|zip|whl|bin|elf|o|a|bc|cpio|img)$/);
    // The patterns of runtime-linux's check of its tracked files.
    assert.doesNotMatch(bytes.toString('latin1'), /-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{35,}|github_pat_\w{60,}|AKIA[A-Z0-9]{16}|sk-[\w-]{36,}/, name + ' looks as if it holds a credential');
    assert.doesNotMatch(name, /(^|\/)(\.env(\..*)?|\.netrc|id_(rsa|ed25519|ecdsa)|.*\.(pem|p12|pfx|key))$/);
  }
});
test('every source has a publisher\'s address, a hash and a word on how it was checked', () => {
  for (const s of sources) {
    assert.match(s.sha256, /^[0-9a-f]{64}$/); assert.ok(s.size > 0 && s.url && s.licence && s.confirmed, s.file);
    assert.ok(['signature', 'checksum', 'git', 'no'].includes(s.verified), s.file);
    for (const text of s.licences) assert.ok(files.includes(place(text)), text);
  }
});
test('every source file belongs to a component, with its licence texts', () => {
  const names = [...sources.map(s => s.file), ...Object.keys(own)];
  assert.equal(new Set(names).size, names.length);
  assert.deepEqual([...new Set(components.flatMap(c => c.source))].sort(), [...names].sort());
  for (const s of sources) {
    const notices = components.filter(c => c.source.includes(s.file)).flatMap(c => c.notices);
    for (const text of s.licences) assert.ok(notices.includes('licences/' + text), `${s.file}: ${text}`);
  }
});
test('every pinned notice file is carried in a notice file of a component', () => {
  const {files: pins} = JSON.parse(fs.readFileSync(at('runtime/notice-files.json')));
  assert.ok(pins.length > 0);
  const notices = components.flatMap(c => c.notices);
  for (const p of pins) {
    const what = `${p.repository} ${p.path}`;
    assert.match(p.commit, /^[0-9a-f]{40}$/, what); assert.match(p.sha256, /^[0-9a-f]{64}$/, what); assert.ok(p.size > 0 && p.why, what);
    assert.equal(p.url, `https://raw.githubusercontent.com/${p.repository}/${p.commit}/${p.path}`, what);
    assert.ok(files.includes('licences/' + p.notice), `${what}: licences/${p.notice} is not in git`);
    assert.ok(notices.includes('licences/' + p.notice), `${what}: no component lists licences/${p.notice}`);
    const text = fs.readFileSync(at('licences/' + p.notice), 'utf8');
    assert.ok(text.includes(`From ${p.repository} at commit ${p.commit}, ${p.path}: ${p.size.toLocaleString('en')} bytes, SHA-256 ${p.sha256}\n`),
      `${what}: licences/${p.notice} does not carry it`);
  }
});
test('the file modes in the source do not depend on who builds it', () => {
  const [command] = fs.readFileSync(at('runtime/tools/collect-source.sh'), 'utf8').match(/git [^|)]*archive --prefix=runtime-gpu\/ HEAD \./);
  const list = execFileSync('bash', ['-o', 'pipefail', '-c', command + ' | tar tvf -'], {cwd: root, maxBuffer: 1 << 24}).toString().trim().split('\n');
  assert.ok(list.length > 20);
  // Root's tar keeps the modes in the archive. Anyone else's takes away what umask 022 does.
  for (const line of list) assert.match(line, /^(drwxr-xr-x|-rwxr-xr-x|-rw-r--r--) /);
});
test('a broken download does not stay, and a wrong file is fetched again', () => {
  const temp = fs.mkdtempSync(os.tmpdir() + '/fetch-');
  try {
    fs.writeFileSync(temp + '/there', 'right'); fs.writeFileSync(temp + '/file', 'half');
    const get = (sum, url) => execFileSync('bash', [fileURLToPath(at('runtime/tools/fetch.sh')), temp + '/file', sum, url], {stdio: 'pipe'});
    const right = createHash('sha256').update('right').digest('hex');
    assert.throws(() => get('0'.repeat(64), 'file://' + temp + '/there'), /pinned/);
    assert.deepEqual(fs.readdirSync(temp).sort(), ['file', 'there']);
    get(right, 'file://' + temp + '/there');
    assert.equal(fs.readFileSync(temp + '/file', 'utf8'), 'right');
    get(right, 'file://' + temp + '/gone');            // nothing to fetch any more
    fs.rmSync(temp + '/file');
    fs.writeFileSync(temp + '/other', 'other');         // the first address has another file: the second is tried
    execFileSync('bash', [fileURLToPath(at('runtime/tools/fetch.sh')), temp + '/file', right, 'file://' + temp + '/other', 'file://' + temp + '/there'], {stdio: 'pipe'});
    assert.equal(fs.readFileSync(temp + '/file', 'utf8'), 'right');
  } finally { fs.rmSync(temp, {recursive: true}); }
});
test('the NVIDIA text record names its runs file by size and SHA-256', () => {
  const records = files.filter(name => /^release\/nvidia-text\/[^/]+\.json$/.test(name) && !/\.(runs|listed|counted)\.json$/.test(name));
  assert.ok(records.length > 0);
  for (const name of records) {
    const {runs_file: pin} = JSON.parse(fs.readFileSync(at(name)));
    const data = fs.readFileSync(at('release/nvidia-text/' + pin.file));
    assert.equal(data.length, pin.size, name);
    assert.equal(createHash('sha256').update(data).digest('hex'), pin.sha256, name);
    assert.equal(JSON.parse(data).record, name.split('/').pop(), name);
  }
});
test('every licence text belongs to a component', () => {
  assert.equal(fs.readFileSync(at('licences/linux/MIT.txt'), 'utf8'), fs.readFileSync(at('LICENSE'), 'utf8'));
  assert.equal(fs.readFileSync(at('licences/linux/MIT-0.txt'), 'utf8'), fs.readFileSync(at('runtime/recipes/gpgpu-sim-linux/programs/MIT-0.txt'), 'utf8'));
  for (const name of ['numba.txt', 'numba-docstrings.txt']) {
    assert.ok(fs.readFileSync(at('licences/linux/' + name)).equals(fs.readFileSync(at('licences/' + name))), 'licences/linux/' + name);
  }
  assert.deepEqual([...new Set(components.flatMap(c => c.notices))].map(name => place(name.slice('licences/'.length))).sort(),
    files.filter(name => name.startsWith('licences/') || name === 'LICENSE').sort());
});
test('the compilers of the recipes are the ones whose source is published', () => {
  const version = file => sources.find(s => file.test(s.file)).version;
  const recipe = name => fs.readFileSync(at(`runtime/recipes/${name}/build.sh`), 'utf8');
  assert.match(recipe('nvptx'), new RegExp(`^EMSCRIPTEN=${version(/^emscripten-4/).replaceAll('.', '\\.')}\\b`, 'm'));
  for (const name of ['gpgpu-sim', 'python-packages']) assert.match(recipe(name), new RegExp(`^EMSCRIPTEN=${version(/^emscripten-3/).replaceAll('.', '\\.')}\\b`, 'm'), name);
});
test('nothing from NVIDIA is in git, and the shortened archives name what was taken out', () => {
  // GPGPU-Sim's three files, NVIDIA's headers and the packages of a CUDA toolkit. The driver has a
  // cuda-math.h of its own, which holds this project's code.
  for (const name of files) {
    assert.doesNotMatch(name, /(^|\/)(cuda_api\.h|cuda_runtime_api\.cc|cuda\.h|cudart?_\w+\.h|cuda_runtime\.h|cuda_fp16\.hp*|libdevice[^/]*|[^/]*nvidia[^/]*)$/i);
    if (name.endsWith('cuda-math.h')) assert.equal(name, 'runtime/recipes/gpgpu-sim/driver/include/cuda-math.h');
  }
  const short = sources.filter(s => s.removed);
  assert.deepEqual(short.map(s => s.removed).sort(), ['gpgpu-sim-files-removed.txt', 'numba-files-removed.txt']);
  for (const s of short) assert.ok(Object.hasOwn(own, s.removed), s.removed);
});
test('no name from cuFile, KvikIO or nvidia-fs is in the code', () => {
  // docs/proposals/getting-data-to-the-gpu.md, R4: the simulated disk is written from NVIDIA's public
  // documentation, without cufile.h, NVIDIA's packages and samples, or KvikIO's sources, and copies no
  // type name, error code or structure of cuFile. A name is what a check can see; a structure or a value
  // copied under another name it cannot, and docs/clean-room/ records what each author read for that.
  // Prose may name these things: docs/, licences/ and Markdown are not checked. A comment in code may not.
  const code = files.filter(name => !/^(docs|licences)\//.test(name) && !name.endsWith('.md') && name !== 'tests/tree.test.mjs');
  for (const name of code) {
    assert.doesNotMatch(name, /(^|\/)([^/]*cufile[^/]*|[^/]*kvikio[^/]*|nvidia-fs[^/]*|nvfs[^/]*|gdscheck[^/]*|gdsio[^/]*)$/i, name);
    assert.doesNotMatch(fs.readFileSync(at(name), 'latin1'), /\w*cufile\w*|\bCU_FILE_\w+|\bkvikio\b|\bnvfs_\w+|\bgds_stats\b|\bgdscheck\b|\bgdsio\b/i, name);
  }
});
test('no private address, work folder, session or model is named', () => {
  // Licence texts keep every address that their authors wrote.
  const ours = files.filter(name => !name.startsWith('licences/'));
  for (const name of ours) {
    const text = fs.readFileSync(at(name), 'utf8');
    for (const [address] of text.matchAll(/[\w.+-]+@[\w-]+(\.[\w-]+)*\.[a-z]{2,}\b/gi))
      assert.match(address, /^(noreply@github\.com|user@github\.com)$/, `${name}: ${address}`);
    assert.doesNotMatch(text, /\/tmp\/[a-z]+-0\/|\/home\/user\/|claude\.ai\/code|session_[0-9A-Za-z]{20}|github\.com\/snowch\/|\/work\/|\bgsr\b/, name);
    if (name !== 'tests/tree.test.mjs') assert.doesNotMatch(text, /\b(claude|anthropic|openai|chatgpt|gemini|copilot)\b/i, name);
  }
});
test('the build uses plain paths, however the folder is given', () => {
  const temp = fs.realpathSync(fs.mkdtempSync(os.tmpdir() + '/plain-'));
  try {
    fs.mkdirSync(temp + '/a'); fs.symlinkSync(temp + '/a', temp + '/link');
    const where = BUILD => execFileSync('bash', [fileURLToPath(at('runtime/build.sh')), 'where'], {stdio: 'pipe', env: {...process.env, BUILD, DOWNLOADS: temp + '/d', OUT: temp + '/o'}}).toString();
    for (const given of ['/a', '/a/../a', '/link', '/./a/']) assert.match(where(temp + given), new RegExp(`^build ${temp}/a\n`), given);
    assert.throws(() => where(temp + '/with space'));
  } finally { fs.rmSync(temp, {recursive: true}); }
});
test('the workflows pin their actions, and a job may write only where it must', () => {
  const allowed = {
    'checks.yml': [], 'release.yml': ['publish: attestations', 'publish: contents', 'publish: id-token'],
    'pages.yml': ['deploy: id-token', 'deploy: pages'], 'weekly.yml': ['report: actions', 'report: issues'],
    'upstream.yml': ['pyodide: issues']};
  assert.deepEqual(files.filter(name => name.startsWith('.github/workflows/')).map(name => name.slice(18)).sort(), Object.keys(allowed).sort());
  for (const [name, writes] of Object.entries(allowed)) {
    const text = fs.readFileSync(at('.github/workflows/' + name), 'utf8');
    assert.match(text, name === 'checks.yml' ? /^permissions:\n  contents: read\n/m : /^permissions: \{\}\n/m);
    for (const [, use] of text.matchAll(/uses: (\S+)/g)) assert.match(use, /@[0-9a-f]{40}$/);
    const found = [];
    let job;
    for (const line of text.slice(text.indexOf('\njobs:')).split('\n')) {
      job = line.match(/^  ([\w-]+):$/)?.[1] ?? job;
      const write = line.match(/^      ([\w-]+): write$/)?.[1];
      if (write) found.push(`${job}: ${write}`);
    }
    assert.deepEqual(found.sort(), writes);
    assert.doesNotMatch(text, /write-all|pull_request_target|secrets\./);
    if (name === 'release.yml') assert.doesNotMatch(text, /ALLOW_OTHER_TOOLS:/);
    assert.equal(text.includes('id-token') && name === 'checks.yml', false);
  }
});

test('a release builds every file again, and stops when a byte differs', () => {
  const text = fs.readFileSync(at('.github/workflows/release.yml'), 'utf8');
  const build = text.slice(text.indexOf('\n  build:\n'), text.indexOf('\n  publish:\n'));
  // Built from source, then compared, and only then made into release files. Nothing may skip the comparison.
  const order = ['run: runtime/build.sh\n', 'run: node runtime/tools/assets.mjs --compare\n', 'tools/release/make.py release '].map(step => build.indexOf(step));
  assert.ok(order[0] > 0 && order[0] < order[1] && order[1] < order[2], String(order));
  assert.doesNotMatch(build, /continue-on-error|actions\/cache|\|\|/);
  assert.match(text, /^    needs: \[plan, build\]\n/m);

  const copy = fs.mkdtempSync(os.tmpdir() + '/compare-');
  try {
    for (const folder of ['runtime/tools', 'release', 'out/runtime']) fs.mkdirSync(`${copy}/${folder}`, {recursive: true});
    fs.copyFileSync(at('runtime/tools/assets.mjs'), copy + '/runtime/tools/assets.mjs');
    const names = ['worker.mjs', 'nvptx.wasm', 'gpgpusim.config', 'simulated-gpu.so'], run = (...args) => execFileSync('node', [copy + '/runtime/tools/assets.mjs', ...args], {stdio: 'pipe'}).toString();
    for (const name of names) fs.writeFileSync(`${copy}/out/runtime/${name}`, name);
    run();
    assert.match(run('--compare'), /All built files are the listed ones/);
    for (const name of names) {
      fs.writeFileSync(`${copy}/out/runtime/${name}`, name + '!');
      assert.throws(() => run('--compare'), error => error.status === 1 && error.stdout.toString().startsWith(name + ' differs'));
      fs.writeFileSync(`${copy}/out/runtime/${name}`, name);
    }
  } finally { fs.rmSync(copy, {recursive: true}); }
});

test('the checks hand out no built file, and a release tests what it publishes', () => {
  // Before the first release nobody may get the files without their notices and sources.
  assert.doesNotMatch(fs.readFileSync(at('.github/workflows/checks.yml'), 'utf8'), /upload-artifact|download-artifact|gh release|path: (out|build)/);
  const cached = [...fs.readFileSync(at('.github/workflows/checks.yml'), 'utf8').matchAll(/^          path: (.*)$/gm)].map(([, path]) => path);
  assert.deepEqual(cached, ['downloads'], 'only source archives are kept between runs');
});

test('a job of a workflow runs only when it may', () => {
  // The number of this repository on GitHub goes into six places: the four workflows, tools/release/pipeline.py and its test.
  // It is 0 until the repository exists, and then no release job runs.
  const main = "github.repository_id == '1509599048' && github.ref == 'refs/heads/main'";
  const after = "github.event.workflow_run.conclusion == 'success' && github.event.workflow_run.head_sha == github.sha && github.event.workflow_run.head_repository.full_name == github.repository))";
  const jobs = {
    'release.yml': {
      // Only for a push to main whose checks passed. A pull request's checks start the workflow too.
      plan: ['', `${main} && (github.event_name == 'workflow_dispatch' || (github.event.workflow_run.event == 'push' && ${after}`],
      build: ['plan', "needs.plan.outputs.action == 'build'"],
      publish: ['[plan, build]', "!cancelled() && needs.plan.result == 'success' && (needs.plan.outputs.action == 'verify' || (needs.plan.outputs.action == 'build' && needs.build.result == 'success'))"]},
    'pages.yml': {
      plan: ['', `${main} && (github.event_name == 'workflow_dispatch' || (${after}`],
      site: ['plan', "needs.plan.outputs.changed == 'true' || github.event_name == 'workflow_dispatch'"],
      deploy: ['[plan, site]', ''], check: ['[plan, deploy]', '']},
    'weekly.yml': {
      gate: ['', main], check: ['gate', "needs.gate.outputs.run == 'true'"],
      report: ['[gate, check]', "${{ !cancelled() && needs.gate.outputs.run == 'true' }}"]},
    'upstream.yml': {pyodide: ['', main]}};
  for (const [file, wanted] of Object.entries(jobs)) {
    const text = fs.readFileSync(at('.github/workflows/' + file), 'utf8'), found = {};
    for (const part of text.slice(text.indexOf('\njobs:\n') + 7).split(/^(?=  [\w-]+:$)/m)) {
      const rule = part.match(/^    if: (?:>-\n((?:      .*\n)+)|(.*)\n)/m), needs = part.match(/^    needs: (.*)$/m);
      found[part.match(/^  ([\w-]+):/)[1]] = [needs?.[1] ?? '', (rule?.[1] ?? rule?.[2] ?? '').trim().split(/\s+/).join(' ')];
    }
    assert.deepEqual(found, wanted, file);
  }
  for (const file of ['checks.yml', 'release.yml'])
    assert.match(fs.readFileSync(at('.github/workflows/' + file), 'utf8'), /- name: Install the compilers.*\n        timeout-minutes: 10\n/, file);
  const release = fs.readFileSync(at('.github/workflows/release.yml'), 'utf8'), pages = fs.readFileSync(at('.github/workflows/pages.yml'), 'utf8');
  // Checked, then attested, then public.
  const order = ['pipeline.py stage', 'actions/attest-build-provenance@', 'pipeline.py publish'].map(step => release.indexOf(step));
  assert.ok(order[0] > 0 && order[0] < order[1] && order[1] < order[2], String(order));
  assert.match(release, /\n    workflows: \[Checks\]\n    types: \[completed\]\n    branches: \[main\]\n/);
  assert.match(pages, /\n    workflows: \[Release\]\n    types: \[completed\]\n    branches: \[main\]\n/);
  // A newer job that waits cancels an older one that waits. So a takedown does not queue with other deploys.
  assert.match(pages, /\n      group: pages-site-\$\{\{ github\.event_name \}\}\n      cancel-in-progress: false\n/);
  // The last look is in the job that deploys, with nothing between them. It reads takedowns from the names of the runs.
  const deploy = pages.slice(pages.indexOf('\n  deploy:\n'), pages.indexOf('\n  check:\n'));
  assert.match(deploy, /hosting\.py look "\$RUNNER_TEMP\/plan\.json"\n        env:\n(?:          .*\n)+      - id: deploy\n        uses: actions\/deploy-pages@/);
  assert.doesNotMatch(pages, /continue-on-error/);
  assert.match(pages, /^run-name: \$\{\{ github\.event_name == 'workflow_dispatch' && format\('Take down \{0\}', inputs\.suspend\) \|\| 'Pages' \}\}$/m);
});
