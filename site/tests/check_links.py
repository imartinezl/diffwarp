"""Every link of the built site leads somewhere.

Reads the pages of a build (`site/dist/`) and follows, without a browser or a network, every
address that a page gives inside the site: the `href` of its links and style sheets and the
`src` of its scripts and images. A page or a file has to exist, and a `#name` at the end of a
link has to be the `id` of something in the page that it leads to.

    python site/tests/check_links.py [folder of the build] [base path]

from the root of the repository, after `npm run build`. The base path is the one that the site
was built with (`SITE_BASE`: `/diffwarp` on GitHub Pages, nothing when it is served at the root).
An address that starts with `/` and not with the base path is counted as broken: it would work
at the root and not where the site is published.

It needs only Python. Addresses of other sites (`https://...`) are not followed.
"""

import html
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
ADDRESS = re.compile(r"""<(a|link|script|img|source)\b[^>]*?\b(href|src)="([^"]*)\"""")
ELSEWHERE = re.compile(r"^([a-z][a-z0-9+.-]*:|//)", re.IGNORECASE)  # https:, mailto:, data:, //host


def main() -> int:
    dist = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "site" / "dist"
    base = (sys.argv[2] if len(sys.argv) > 2 else "").rstrip("/")
    dist = dist.resolve()
    if not (dist / "index.html").exists():
        print("No build in %s: run `npm run build` in site/ first." % dist)
        return 2

    pages = {}
    for file in sorted(dist.rglob("*.html")):
        text = file.read_text(encoding="utf-8")
        pages[file] = (text, set(re.findall(r'\bid="([^"]+)"', text)))

    broken, checked = [], 0
    for file, (text, _) in pages.items():
        for address in sorted({match[2] for match in ADDRESS.findall(text)}):
            address = html.unescape(address)
            if not address or ELSEWHERE.match(address):
                continue
            path, _, anchor = address.partition("#")
            path = path.partition("?")[0]
            checked += 1
            if path.startswith("/"):
                if base and not (path == base or path.startswith(base + "/")):
                    broken.append((file, address, "outside the base path %s" % base))
                    continue
                target = dist / path[len(base) :].lstrip("/")
            else:
                target = file.parent / path if path else file
            target = target.resolve()
            if target.is_dir():
                target = target / "index.html"
            if not target.exists():
                broken.append((file, address, "nothing there"))
            elif anchor and anchor != "_top" and target in pages and anchor not in pages[target][1]:
                broken.append((file, address, "no such place in the page"))

    print("%d pages, %d addresses checked, %d broken" % (len(pages), checked, len(broken)))
    for file, address, why in broken[:60]:
        print("  %s -> %s: %s" % (file.relative_to(dist), address, why))
    if len(broken) > 60:
        print("  ... and %d more" % (len(broken) - 60))
    return 1 if broken else 0


if __name__ == "__main__":
    sys.exit(main())
