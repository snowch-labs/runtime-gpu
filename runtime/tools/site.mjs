// SPDX-License-Identifier: MIT
// The addresses of the version that this tree builds. release/site.json is the one
// place that sets them.
import fs from 'node:fs';

export const site = JSON.parse(fs.readFileSync(new URL('../../release/site.json', import.meta.url)));
export const tag = `${site.runtime}-${site.version}`;
export const home = site.origin + site.folder;                     // the runtime's site on Pages
export const folder = `${home}${site.version}/`;                   // this version's own folder there
export const notices = folder + 'index.html';
export const release = `https://github.com/${site.repository}/releases/tag/${tag}`;
export const download = file => `https://github.com/${site.repository}/releases/download/${tag}/${file}`;
