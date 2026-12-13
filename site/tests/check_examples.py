"""Runs the Python examples of the pages against the library.

    PYTHONPATH=src python site/tests/check_examples.py          (from the root of the repository)

The blocks of a page are run in order and share their names, as a reader who copies them one
after another would have them. A block is left out when it would compile something on this
machine (`gradient="kernel"`, `torch.compile`, `compiled=True`): those are listed at the end.
The pages of the API are not read: `scripts/build_api.py` writes them, and their blocks are
signatures, not examples. What a comment of an example says about a result is not checked here.
"""
import pathlib
import re
import sys
import time
import traceback

DOCS = pathlib.Path(__file__).resolve().parent.parent / "src" / "content" / "docs"
GENERATED = "api"
COMPILES = ('gradient="kernel"', "torch.compile(", "compiled=True")
BLOCK = re.compile(r"^```python\n(.*?)^```", re.M | re.S)


def main():
    failed, left_out, ran = [], [], 0
    for page in sorted(DOCS.rglob("*.md*")):
        if page.relative_to(DOCS).parts[0] == GENERATED:
            continue
        blocks = BLOCK.findall(page.read_text())
        if not blocks:
            continue
        names = {"__name__": "__example__"}
        start = time.perf_counter()
        for number, code in enumerate(blocks, 1):
            where = "%s, block %d" % (page.relative_to(DOCS), number)
            if any(mark in code for mark in COMPILES):
                left_out.append(where)
                continue
            try:
                exec(compile(code, where, "exec"), names)
                ran += 1
            except Exception:
                failed.append(where)
                print("FAILED: %s\n%s" % (where, traceback.format_exc(limit=-2)))
        print("%-40s %2d blocks  %5.1f s" % (page.relative_to(DOCS), len(blocks), time.perf_counter() - start))
    print("\n%d blocks ran, %d failed, %d left out (they compile):" % (ran, len(failed), len(left_out)))
    for where in left_out:
        print("  " + where)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
