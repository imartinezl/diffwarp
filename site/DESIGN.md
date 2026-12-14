# The design of the site

This page says what the site looks like and why, so that a new page or figure can be made to belong. `README.md` says how the site is built and tested.

## The idea: lines that never cross

A warp of this library is a map that moves the points of an axis without changing their order. Draw the path of each point over time and you get a family of lines that bunch and spread and never cross. That drawing is the whole site:

- The **interface is ink on paper**. Text, lines, buttons and the logo have no colour.
- **Colour belongs to the mathematics**, and each of the three pigments means one thing everywhere: **blue** is what a map gives, **green** is a velocity to the right (and a check that passed), **red** is a velocity to the left (and something that went wrong). A velocity in the plane has no sign and is drawn in ink.
- **The marks of the site are computed, not drawn.** The rule under the title of a page is a ruler whose ticks have been carried by a flow; the field of that flow comes from the address of the page, so every page has its own. The rule at the foot of the page is the same flow undone. The logo and the icon are seven lines of a fixed flow. On the home page the letters of the title ride the flow of the figure under them: each letter is where its place on the axis has been carried to, and as wide as that place has become. All of it uses `src/lib/warp-core.js`, the closed form that the figures use and that `npm test` compares with the library.
- **Lines, not boxes.** Sections are separated by hairlines and numbered (`01`, `02`); figures are numbered (`Fig. 1`) and have a rule over them and no frame; a note is a line at the side with a label; a table has rules across and none down. Corners are 2 px and nothing casts a shadow.

Nothing decorative is left that says something false: there are no particles, no flow fields of a library that is one-dimensional at heart, no numbers that were not measured.

## The three directions that were considered

| | Idea | For | Against |
|---|---|---|---|
| **Lines that never cross** (chosen) | Paper and ink; the site's marks are flows computed with the library's own closed form | Comes from what the library does and from nothing else; the same in light and in dark; good for long reading; the mark of each page is true | Quiet: it has to be carried by typography and by the figures |
| Strip chart | The paper of a chart recorder: a faint grid everywhere, traces in pen colours, the page as a roll that stretches | Close to time series; warm | A retro costume; a grid behind every page is a common look; says nothing about images or volumes |
| Instrument | A dark panel like an oscilloscope: bright traces, dials, read-outs | Makes the playground the centre | Dark only in spirit; tiring for the lessons; a gimmick once the novelty passes |

A fourth, with particles carried by a field, was dropped at once: it is the look of every site about flows, and it suggests a two-dimensional library.

Two good parts of the others were kept: the precision of an instrument in the controls (a slider is a ruler with a tick every tenth and a cursor; read-outs are in the monospace), and rulers with ticks as the ornament.

## The system

Everything is a CSS variable of `src/styles/theme.css`. Starlight reads the `--sl-*` ones, which are set from the `--dw-*` ones.

### Colour

| | Light | Dark | For |
|---|---|---|---|
| `--dw-paper` | `#f6f3ec` | `#10131a` | the page |
| `--dw-well` | `#eeeae0` | `#181c26` | what is set into the page: code, fields |
| `--dw-ink` | `#191813` | `#ece8dd` | text, lines, buttons |
| `--dw-ink-2` | `#55524a` | `#b9b5aa` | text that comes second |
| `--dw-ink-3` | `#6b685e` | `#918e85` | labels and captions |
| `--dw-hair` | `#d8d3c5` | `#2c313e` | hairlines |
| `--dw-blue` | `#2440d0` | `#8fa6ff` | what a map gives; links are underlined with it |
| `--dw-green` | `#0a7558` | `#45cfa3` | a velocity to the right; a check that passed |
| `--dw-red` | `#bd3810` | `#ff8058` | a velocity to the left; a warning |

Contrast of text against the page and against the well, by the WCAG formula: ink 16.0 and 14.8 (light), 15.2 and 13.9 (dark); ink-2 7.0 and 6.5, 9.1 and 8.3; ink-3 5.0 and 4.6, 5.7 and 5.2; blue 7.0 and 6.4, 8.0 and 7.4; green 5.1 and 4.7, 9.5 and 8.7; red 5.1 and 4.7, 7.5 and 6.9. All are over the 4.5 that AA asks of text.

The series of a chart (`--dw-c1` to `--dw-c8`, blue first) and the three steps of an ordered series (`--dw-o1` to `--dw-o3`, one hue) were chosen with a validator that checks that neighbours stay apart for colour-blind readers, on each paper. It passes both. In light, four of the eight colours are under 3:1 against the paper; that is allowed because every series is also named in a legend and every chart has its numbers as a table under it.

### Type

Three families, all variable, all served by the site (no request to another server):

| | Family | For |
|---|---|---|
| `--dw-font-sans` | Archivo, with its width axis (62 to 125) | titles, the interface, labels, tables, captions |
| `--dw-font-serif` | Newsreader, upright and italic | the running text |
| `--dw-font-mono` | Inconsolata | code, numbers that are read off, section numbers |

The width axis is the reason for Archivo: a letter can get narrower and wider, which is what a warp does to an axis. It is used in the title of the home page, in the word "diffwarp" of the bar (its letters go from narrow to wide), in the labels in capitals (82%) and in the titles of the index of the home page, which widen under the pointer.

Running text is 1.1875rem with a leading of 1.6 and lines of 40rem at most; on a phone it is 1.09rem. Figures, code and tables may be wider than the text. Labels in capitals are 0.72rem with 0.09em between letters.

### Motion

Two durations: `--dw-fast` (120 ms) for what answers a pointer, `--dw-slow` (420 ms) for what changes state. What moves is a line being drawn, an arrow sliding, a title widening: never a page. Nothing moves on scroll and scrolling is the browser's. With "reduce motion" the transitions that move things are off, the figures do not play by themselves, and the title of the home page is still, at half of its time.

### Code

Code blocks use the themes Vitesse (dark and light) on the well, with a hairline and no window bar; a shell block has the label "Shell".

## Where it is

| | |
|---|---|
| `src/styles/theme.css` | the variables |
| `src/styles/site.css` | the bar, the sidebar, the list of headings as a ruler, the top of a page, running text, tables, notes, the home page, the glossary as a dictionary, print |
| `src/styles/figures.css` | figures, their controls, charts |
| `src/lib/marks.js` | the fields and lines of the rules and of the logo, with no DOM |
| `src/components/WarpRule.astro`, `Mark.astro` | a rule; the logo |
| `scripts/build_marks.mjs` | writes `public/favicon.svg` from the lines of the logo |
| `src/components/PageTitle.astro`, `Footer.astro` | the top of a page (where it is, title, rule) and its foot (the rule undone) |
| `src/components/Header.astro` | the bar |
| `src/components/Hero.astro`, `src/lib/hero-demo.js` | the top of the home page and of the page of an address with nothing behind it |
| `src/components/Ledger.astro`, `LedgerItem.astro`, `StartIndex.astro` | the numbered rows and the index of the home page; the index counts its pages when the site is built |

## What changed in the redesign

- New tokens, three typefaces, and the styles of every part of the page listed above.
- The home page: the title and the figure are one piece on one axis; cards were replaced by numbered rows and an index; a figure of a square was added.
- A top and a foot of their own for every page; a logo and an icon computed from a flow.
- Figures without frames, numbered; controls redrawn; velocities in the plane in ink.
- Charts with a new palette, checked on both papers.
- The glossary is laid out as a dictionary; the page for an unknown address has its own words.
- The playground keeps everything it did; its top is shorter so that the instrument starts higher.

No address, link, figure, number or algorithm changed. `src/lib/hero-demo.js` is the only script of a figure that was rewritten, and it calls the same `cpaFlow`.

## What was added, and its licence

| Package | Version | Licence | Why |
|---|---|---|---|
| `@fontsource-variable/archivo` | 5.3.1 | OFL-1.1 | the grotesque, with the width axis |
| `@fontsource-variable/newsreader` | 5.3.1 | OFL-1.1 | the text serif |
| `@fontsource-variable/inconsolata` | 5.3.1 | OFL-1.1 | the monospace |

The licences are what the public npm registry declares for those versions. The packages have no dependencies and no install scripts. The themes of the code blocks come with Shiki, which the site already used: no package was added for them, and their licence was not looked up again.

## What was checked

- `npm test`: 32 of 32.
- A build as it is served (`SITE_BASE=/diffwarp`): 38 pages; `tests/check_links.py`: 0 broken addresses; the fonts are under the base path.
- `tests/check_playground.py` (36 states) and `tests/check_examples.py` (39 blocks ran, 3 left out because they compile).
- Every page at 375 px, and eight pages at 768, 1024 and 1280 px: nothing wider than the screen.
- By eye, light and dark, in the preview: the home page, a lesson with figures, the playground, a page of the guide with tables and notes, a page of the API, a page of benchmarks, the glossary, the page of an unknown address, the search dialog.
- Weight of the home page, compressed: 9 kB of HTML, 23 kB of styles, 42 kB of scripts, and about 180 kB of fonts (240 kB where italics are used).

## What is not done, or not checked

- Seen only in the browser of the preview (Chromium). Not opened in Safari or Firefox, on a real phone, or with a screen reader; the keyboard was not walked through by hand.
- No Lighthouse run; the weights above were measured from the files.
- The fonts are not preloaded: on a first visit the text may show for a moment in the fallback fonts, and the title of the home page is measured again when they arrive.
- The bar, the sidebar and the list of headings keep the structure of Starlight, restyled.
- The inside of the playground is laid out as before; on a screen 900 px tall it does not fit without scrolling.
- Newsreader has no Greek letters; the pages do not use any today.
- `src/assets/logo.svg` is no longer used.
