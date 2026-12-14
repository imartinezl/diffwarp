import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';

// At the root when developing; GitHub Pages serves a project under its name (SITE_BASE=/diffwarp).
// So that the pages work under any base path, the links between them are relative in Markdown
// ('../quickstart/') and go through `withBase` (src/sections.ts) in components.
const base = process.env.SITE_BASE || '/';

// What the workflow that publishes the site sets (.github/workflows/site.yml), and nothing else does:
// the address of the site, for its sitemap and the canonical address of each page, and the address of
// the repository, for a link in the bar at the top. The workflow gives the second only while the
// repository is public.
const site = process.env.SITE_URL || undefined;
const repository = process.env.SITE_REPO || '';

export default defineConfig({
  site,
  base,
  integrations: [
    starlight({
      title: 'diffwarp',
      description: 'Differentiable warps in PyTorch: increasing maps of an interval, and maps of a square or a box, with an exact inverse.',
      social: repository ? [{ icon: 'github', label: 'GitHub', href: repository }] : [],
      // The typefaces are served by the site itself (three packages of @fontsource-variable, OFL 1.1):
      // Archivo with its width axis, Newsreader upright and italic, Inconsolata. See DESIGN.md.
      customCss: [
        '@fontsource-variable/archivo/wdth.css',
        '@fontsource-variable/newsreader/wght.css',
        '@fontsource-variable/newsreader/wght-italic.css',
        '@fontsource-variable/inconsolata/wght.css',
        './src/styles/theme.css',
        './src/styles/site.css',
        './src/styles/figures.css',
      ],
      components: {
        Footer: './src/components/Footer.astro',
        Header: './src/components/Header.astro',
        Hero: './src/components/Hero.astro',
        MarkdownContent: './src/components/MarkdownContent.astro',
        PageTitle: './src/components/PageTitle.astro',
      },
      // Code: ink on a well of the paper, in the monospace of the site, with no frame but a hairline
      expressiveCode: {
        themes: ['vitesse-dark', 'vitesse-light'],
        styleOverrides: {
          borderRadius: '2px',
          borderWidth: '1px',
          borderColor: 'var(--dw-hair)',
          codeBackground: 'var(--dw-well)',
          codeFontFamily: 'var(--dw-font-mono)',
          codeFontSize: '0.9375rem',
          codeLineHeight: '1.55',
          codePaddingBlock: '0.9rem',
          codePaddingInline: '1.1rem',
          uiFontFamily: 'var(--dw-font-sans)',
          uiFontSize: '0.8125rem',
          focusBorder: 'var(--dw-blue)',
          frames: {
            frameBoxShadowCssValue: 'none',
            editorActiveTabIndicatorTopColor: 'var(--dw-ink)',
            editorActiveTabIndicatorBottomColor: 'transparent',
            editorActiveTabBackground: 'var(--dw-well)',
            editorActiveTabForeground: 'var(--dw-ink)',
            editorActiveTabBorderColor: 'transparent',
            editorTabBarBackground: 'var(--dw-paper)',
            editorTabBarBorderColor: 'var(--dw-hair)',
            editorTabBarBorderBottomColor: 'var(--dw-hair)',
            editorBackground: 'var(--dw-well)',
            terminalBackground: 'var(--dw-well)',
            terminalTitlebarBackground: 'var(--dw-paper)',
            terminalTitlebarForeground: 'var(--dw-ink-3)',
            terminalTitlebarBorderBottomColor: 'var(--dw-hair)',
            terminalTitlebarDotsOpacity: '0',
            inlineButtonBackground: 'var(--dw-ink-3)',
            inlineButtonForeground: 'var(--dw-ink)',
            inlineButtonBorder: 'var(--dw-ink-3)',
            tooltipSuccessBackground: 'var(--dw-ink)',
            tooltipSuccessForeground: 'var(--dw-paper)',
          },
        },
      },
      routeMiddleware: './src/routeData.ts',
      // One group per section of the site: a page shows only its own (src/routeData.ts)
      sidebar: [
        {
          label: 'Learn',
          items: [
            'learn/what-is-a-warp',
            'learn/fields-and-flows',
            'learn/closed-form',
            'learn/inverse-and-time',
            'learn/four-families',
            'learn/parameters',
            'learn/aligning-signals',
            'learn/two-dimensions',
          ],
        },
        {
          label: 'Guide',
          items: [
            { label: 'Start', items: ['guide/install', 'guide/quickstart'] },
            {
              label: 'One dimension',
              items: [
                'guide/shapes-and-batches',
                'guide/composition',
                'guide/variable-length',
                'guide/cell-widths',
                'guide/periodic',
                'guide/joint-alignment',
              ],
            },
            { label: 'Two and three dimensions', items: ['guide/box-warp', 'guide/triangle-warp'] },
            { label: 'Performance', items: ['guide/memory-and-compilation', 'guide/nvidia'] },
          ],
        },
        { label: 'API', items: ['api', 'api/warps', 'api/box-and-triangle', 'api/bases', 'api/functional', 'api/losses'] },
        {
          label: 'Benchmarks',
          items: [
            'benchmarks',
            'benchmarks/families',
            'benchmarks/parameters',
            'benchmarks/memory',
            'benchmarks/box-warp',
            'benchmarks/triangle-warp',
          ],
        },
        { label: 'About', items: ['about/status', 'about/glossary', 'about/references'] },
      ],
    }),
  ],
});
