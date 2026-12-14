# The site of diffwarp

A static site made with [Astro](https://astro.build) and [Starlight](https://starlight.astro.build): the pages are Markdown, and the figures are JavaScript with no framework. [DESIGN.md](DESIGN.md) says what it looks like and why.

```bash
npm install        # once; `.npmrc` takes the packages from the public npm registry
npm run dev        # the site at http://localhost:4321, rebuilt as the files change
npm run build      # the static site, in dist/
npm test           # the JavaScript of the figures against numbers that the Python library computed; the charts; the glossary
```

It needs Node 22 or later.

## Where things are

| | |
|---|---|
| `src/content/docs/` | the pages: one folder per section of the menu (`learn`, `guide`, `api`, `benchmarks`, `about`), and `index.mdx` for the home page |
| `astro.config.mjs` | the title, and the sidebar of each section |
| `src/sections.ts` | the sections of the menu at the top |
| `src/components/` | `Header.astro` (the bar at the top, with the sections), `Hero.astro` (the top of the home page), `PageTitle.astro` and `Footer.astro` (the top and the foot of every other page), `WarpRule.astro` and `Mark.astro` (the rule of a page and the logo, both computed from a flow), `Ledger.astro`, `LedgerItem.astro` and `StartIndex.astro` (the rows and the index of the home page), `Figure.astro`, which puts a figure in a page (`<Figure name="one-cell" />`), `Chart.astro`, which puts a chart of the benchmarks in a page with its table (`<Chart name="families-cost" />`), and `MarkdownContent.astro`, which gives the pages of Learn, Guide and Benchmarks the entries of the glossary |
| `src/routeData.ts` | makes each page show only the sidebar of its section |
| `src/lib/` | the mathematics, with no DOM: `warp-core.js` (the closed-form flow), `families.js` (the other families and the bases), `box-core.js` and `triangle-core.js` (the maps of a square), `alignment.js` (reading signals through warps, and the losses), `optimise.js` (Adam, least squares and the targets of the studies) and `playground-model.js` (the states of the playground and the Python that it writes) |
| `src/lib/figures/` | the figures, one file per page; each is a custom element built on `figure-kit.js`, `panels.js`, `field-panel.js` and `plane-panel.js`. `chart.js` draws every chart of the benchmarks |
| `src/data/benchmarks.json` | the numbers of the charts, written by `scripts/build_benchmarks.py`; `src/lib/chart-scale.js` writes a number and the ticks of an axis |
| `src/lib/marks.js` | the fields and the lines of the rules and of the logo, with no DOM |
| `src/lib/glossary.js`, `glossary-tips.js` | read the entries of the page of the glossary, and show the definition of a word next to it the first time that a page uses it |
| `scripts/` | `build_api.py` writes the pages of `src/content/docs/api/` from the docstrings of the library; `build_benchmarks.py` writes the numbers of the charts from `benchmarks/results/`; `build_marks.mjs` writes the icon of the site (`public/favicon.svg`) from the lines of the logo |
| `tests/` | what `npm test` runs, the script that exports the reference numbers from the library, and the checks of the playground, of the examples and of the links of a build |
| `../.github/workflows/site.yml` | tests and builds the site on every change to it, and publishes it on GitHub Pages (see Publishing, below) |
| `src/styles/` | `theme.css` (the variables: colours, typefaces, sizes), `site.css` (the page and its text), `figures.css` (figures, their controls and charts) |
| `DESIGN.md` | what the site looks like and why: the idea, the colours and what each means, the typefaces, and what a new page or figure should follow |

## The rules

- **Links between pages are relative in Markdown** (`../quickstart/`, not `/guide/quickstart/`), and go through `withBase` in components. GitHub Pages serves the site under `/diffwarp`, and an absolute link would miss that. To build as it is served there: `SITE_BASE=/diffwarp npm run build`, and then `python site/tests/check_links.py site/dist /diffwarp` from the root of the repository follows every link of the build.
- **A figure computes what the library computes.** The files of `src/lib/` without DOM are ports to JavaScript of the library, and `npm test` compares them with `tests/reference.json`, numbers that the library computed: they agree to the rounding of float64. A new port gets its cases there before a figure uses it.
- **The pages of the API are not written by hand.** They come from the docstrings: a change goes in the docstring, and `scripts/build_api.py` writes the pages again.
- **No number of a chart is typed in.** `scripts/build_benchmarks.py` reads the saved outputs of `benchmarks/results/` and writes `src/data/benchmarks.json`; a chart is one entry of that file, and under it the page has the same numbers as a table. A new chart is a new entry in that script. The numbers in the text of a page were read from the same files by hand.
- **A word has one definition**, in `src/content/docs/about/glossary.md`: a heading and a paragraph. The pages show it from there. The forms under which a page may write a word (plurals, "closed-form") are in `src/lib/glossary.js`.
- **The code of a page runs.** `tests/check_examples.py` runs every Python block of the pages written by hand against the library. A number in a comment of an example is not checked by it: it was read off a run when the page was written.

## What follows the library

All of it is run from the root of the repository, with the library importable, and again after the library changes:

```bash
PYTHONPATH=src python site/scripts/build_api.py          # writes the pages of the API again from the docstrings
python site/scripts/build_benchmarks.py                  # writes the numbers of the charts again from benchmarks/results/
PYTHONPATH=src python site/tests/export_reference.py     # writes tests/reference.json again; then `npm test`
PYTHONPATH=src python site/tests/check_playground.py     # runs the Python that the playground writes and compares its maps
PYTHONPATH=src python site/tests/check_examples.py       # runs the Python examples of the pages
python site/tests/check_links.py site/dist /diffwarp     # after `SITE_BASE=/diffwarp npm run build`: follows every link of the build
```

`build_benchmarks.py` needs only Python, and is run again when a benchmark has been run again; the text of the page that quotes its numbers is then brought up to date by hand.

`check_examples.py` leaves out the three blocks that would compile something on the machine (`gradient="kernel"`, `torch.compile` and `compiled=True`), and lists them.

Two things in the ports follow details of the library, and are marked where they are:

- `triangle-core.js` rounds the centres of the cells to float32, because `triangle_mesh` computes them in float32 whatever the precision that it is asked for.
- `alignment.js` makes its grid as `torch.linspace` does. A descent on the variance from the identity reads every series exactly at its samples, where the interpolation has a corner, so its first step depends on the last digit of the grid.

## Publishing

`.github/workflows/site.yml` runs on every push to `main` and every pull request that touches `site/`, `benchmarks/results/` or the workflow itself, and can be started by hand from the Actions tab. It does what a person would do before publishing, in this order:

1. writes the numbers of the charts again and fails if they are not the ones in the repository (a benchmark was run again and `build_benchmarks.py` was not);
2. builds the site as GitHub Pages serves it;
3. runs `npm test`;
4. follows every link of the build (`tests/check_links.py`);
5. on `main`, publishes the build.

The fifth step is off until the repository says so, in two places of its settings on GitHub:

- **Settings > Pages > Build and deployment > Source**: "GitHub Actions".
- **Settings > Secrets and variables > Actions > Variables**: a repository variable `PUBLISH_SITE` with the value `true`.

Until both are done the workflow tests and builds, and publishes nothing. With an account on GitHub Free, Pages needs the repository to be public; and a site on Pages is public even when its repository is private.

The site is then at `https://inigo.tech/diffwarp/`: the account has a domain of its own on GitHub Pages, and `https://<owner>.github.io/diffwarp/` redirects to it. The workflow tells the build three things, which nothing else sets:

| | |
|---|---|
| `SITE_URL` | the address of the site, for its sitemap and for the canonical address of each page |
| `SITE_BASE` | the path under which it is served: `/diffwarp` |
| `SITE_REPO` | the address of the repository, only while the repository is public: the bar at the top and the home page then link to it |

If the domain changes, `SITE_URL` and `SITE_BASE` are the two lines of the workflow to change. `SITE_URL` has to be the address people end up at, not one that redirects to it: the canonical address of a page should be the page itself.

What the workflow does not check is what needs the library, and so PyTorch: that the pages of the API are those of the docstrings, and that the examples and the playground run. Those are the commands of "What follows the library", run by hand before a push.

To stop publishing, delete the variable. To take the site down, unpublish it in Settings > Pages.

## When something looks broken

- **After a page is renamed** (`.md` to `.mdx`, to put a figure or a chart in it), `npm run dev` answers with `UnknownContentCollectionError` until it is started again. A build is not affected.
- **Code blocks with the colours of an old theme**, or a page without styles, after a change to `astro.config.mjs`: `npm run dev` keeps what it had rendered. `npm run dev -- --force` renders everything again. A build is not affected.
- **A figure that does not move** in a window that is in the background is not broken: browsers stop the animation frames of a page that is not in front.
