/**
 * The sections of the site, in the order of the menu at the top.
 *
 * `href` is the page that the menu opens and `under` the start of the paths that belong to
 * the section, both without the base path of the site: `withBase` adds it.
 */
export const sections = [
  { label: 'Learn', href: '/learn/what-is-a-warp/', under: '/learn/' },
  { label: 'Guide', href: '/guide/install/', under: '/guide/' },
  { label: 'Playground', href: '/playground/', under: '/playground/' },
  { label: 'API', href: '/api/', under: '/api/' },
  { label: 'Benchmarks', href: '/benchmarks/', under: '/benchmarks/' },
  { label: 'About', href: '/about/status/', under: '/about/' },
];

const base = import.meta.env.BASE_URL.replace(/\/$/, '');

/** A path of the site with the base path in front: '/guide/' is '/diffwarp/guide/' on GitHub Pages. */
export function withBase(path: string): string {
  return path.startsWith('/') && !path.startsWith('//') ? base + path : path;
}

/** The path of a page without the base path, to compare it with `under`. */
export function withoutBase(pathname: string): string {
  return base && pathname.startsWith(base) ? pathname.slice(base.length) || '/' : pathname;
}
