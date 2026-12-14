/**
 * Writes the icon of the site (public/favicon.svg) from the same lines as its logo
 * (src/lib/marks.js), so that the icon is computed like everything else and not drawn.
 * The icon is the only mark that is a file: the rest are computed when the site is built.
 *
 *   node scripts/build_marks.mjs
 */
import { writeFileSync } from 'node:fs';
import { logoPath } from '../src/lib/marks.js';

const icon = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32" width="32" height="32"><style>rect{fill:#f6f3ec}path{stroke:#191813}@media (prefers-color-scheme:dark){rect{fill:#10131a}path{stroke:#ece8dd}}</style><rect width="32" height="32" rx="3"/><path d="${logoPath(32, 6)}" fill="none" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>\n`;
writeFileSync(new URL('../public/favicon.svg', import.meta.url), icon);
console.log('public/favicon.svg written');
