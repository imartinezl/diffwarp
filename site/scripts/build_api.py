"""Writes the pages of the API reference from the docstrings of the library.

    PYTHONPATH=src python site/scripts/build_api.py          (from the root of the repository)

Every page of `src/content/docs/api/` is written again: what is said there comes from the
library and from the short texts of `PAGES` below, so a change belongs in a docstring or here,
not in the pages.

The docstrings are plain text with one convention, which is all this script knows: paragraphs
separated by blank lines, and entries `name: what it is` for the arguments, whose following lines
are indented. They are turned into Markdown as they are, with the entries as a list, shapes such
as [n_batch, n_points] and values such as "step" set as code, and nothing reworded.
"""
import inspect
import pathlib
import re
import sys

import diffwarp
from diffwarp import basis, box, functional, losses, triangle, warps

OUT = pathlib.Path(__file__).resolve().parent.parent / "src" / "content" / "docs" / "api"
simplex = getattr(diffwarp, "simplex", None)  # not in every version of the library

# The pages: (file, title, description, what the page starts with, the modules it documents)
PAGES = [
    (
        "warps",
        "Warps in one dimension",
        "Warp, CPAWarp, NumericCPAWarp, PiecewiseLinearWarp, RationalQuadraticWarp and ComposedWarp.",
        "The families of increasing maps of an interval. They share the interface of `Warp`, so what is said there holds for all of them: "
        "every warp has `n_params`, the number of parameters of one map, and `domain`, its interval.",
        [warps],
    ),
    (
        "box-and-triangle",
        "Two and three dimensions",
        "BoxWarp and TriangleWarp, and the functions under them.",
        "Maps of a square or of a box onto itself. They are not `Warp`s: their points have two or three coordinates, "
        "and what a `Warp` calls the log-derivative is here the logarithm of the determinant of the Jacobian.",
        [box, triangle] + ([simplex] if simplex else []),
    ),
    (
        "bases",
        "Bases",
        "nodal_basis, step_basis and basis_from_affine: the parameters of a velocity field.",
        "What the parameters of a `CPAWarp` are: a basis is a matrix whose columns are velocity fields, and the parameters say how much of each. "
        "[Which parameters to optimise](../../learn/parameters/) shows the difference between the first two.",
        [basis],
    ),
    (
        "functional",
        "Functional",
        "The functions under the classes: flows, splines, resampling and padding.",
        "The functions that the classes call, on plain tensors. They do not check their inputs: the classes do.",
        [functional],
    ),
    (
        "losses",
        "Losses",
        "What joint alignment minimises: variances, a prior, centring and inverse consistency.",
        "What is minimised to align the series of a class, and what goes with it. [Joint alignment losses](../../guide/joint-alignment/) is the guide to them.",
        [losses],
    ),
]

NOTE = "<!-- Written by scripts/build_api.py from the docstrings of the library: change those, not this page -->"
CODE = re.compile(r"(`[^`]*`)")
SHAPE = re.compile(r"(?<![\w`])(?:[A-Za-z_]\w*)?\[[^\[\]`]*\]")  # [n_batch, n_points], K[i, j]
VALUE = re.compile(r'"[A-Za-z_][\w.-]*"')  # "step", "closed_form"


def inline(text, values=True):
    """A piece of a docstring as Markdown: shapes and quoted values as code, and the characters
    that Markdown would read as marks escaped. What is already between backticks is left alone.
    `values` is off for the text of a module, where a word between quotes is only a word."""
    out = []
    for i, piece in enumerate(CODE.split(text)):
        if i % 2:
            out.append(piece)
            continue
        piece = SHAPE.sub(lambda m: "`%s`" % m.group(0), piece)
        if values:
            piece = VALUE.sub(lambda m: "`%s`" % m.group(0), piece)
        for j, part in enumerate(CODE.split(piece)):
            if j % 2 == 0:
                part = part.replace("\\", "\\\\").replace("*", "\\*").replace("_", "\\_").replace("<", "&lt;").replace("[", "\\[").replace("]", "\\]")
            out.append(part)
    return "".join(out)


def markdown(doc, arguments=(), values=True):
    """The text of a docstring as Markdown. `arguments` are the names that can start an entry."""
    blocks = []
    for block in re.split(r"\n\s*\n", doc.strip()):
        items = []  # (kind, head, lines): a paragraph, an entry of an argument, or an item of a list
        for line in block.split("\n"):
            entry = re.match(r"^(\w+(?:, \w+)*): (.*)$", line)
            item = re.match(r"^ {0,3}(-|\d+\.) (.*)$", line)
            if entry and all(name in arguments for name in entry.group(1).split(", ")):
                items.append(["entry", entry.group(1), [entry.group(2)]])
            elif item:
                items.append(["bullet" if item.group(1) == "-" else "number", item.group(1), [item.group(2)]])
            elif line.startswith(" ") and items and items[-1][0] != "text":
                items[-1][2].append(line.strip())
            elif items and items[-1][0] == "text":
                items[-1][2].append(line.strip())
            else:
                items.append(["text", None, [line.strip()]])
        lines = []
        for k, (kind, head, text) in enumerate(items):
            body = inline(" ".join(text), values)
            if kind == "text":
                lines += ([""] if k else []) + [body]
            elif kind == "entry":
                names = ", ".join("`%s`" % name for name in head.split(", "))
                lines += ([""] if k and items[k - 1][0] == "text" else []) + ["- **%s**: %s" % (names, body)]
            else:
                lines += ([""] if k and items[k - 1][0] == "text" else []) + ["%s %s" % ("-" if kind == "bullet" else head, body)]
        blocks.append("\n".join(lines))
    # Two blocks of entries with a blank line between them are one list: without the blank line,
    # so that Markdown does not space its items out
    out = blocks[0]
    for before, block in zip(blocks, blocks[1:]):
        one_list = before.rsplit("\n", 1)[-1].startswith("- **`") and block.startswith("- **`")
        out += ("\n" if one_list else "\n\n") + block
    return out


def summary(doc):
    """The first sentence of a docstring, for the tables of the index."""
    first = " ".join(doc.strip().split("\n\n")[0].split())
    end = re.search(r"(?<![.\d])\.(?=\s|$)", first)
    return inline(first[: end.start() + 1] if end else first).replace("|", "\\|")


def signature(name, obj, drop_self=False):
    """`name(arguments)`, on several lines when it is long."""
    parameters = list(inspect.signature(obj).parameters.values())
    if drop_self:
        parameters = parameters[1:]
    parts = [str(p) for p in parameters]
    one_line = "%s(%s)" % (name, ", ".join(parts))
    if len(one_line) <= 72:  # what fits in the column of a page without scrolling
        return one_line
    return "%s(\n%s\n)" % (name, "\n".join("    %s," % part for part in parts))


def names_of(obj, drop_self=False):
    return [p for p in inspect.signature(obj).parameters][1 if drop_self else 0 :]


def home(module, name):
    """Where a name is imported from: `diffwarp` when it is there, its module when not."""
    return "diffwarp" if getattr(diffwarp, name, None) is getattr(module, name) else module.__name__


def members(cls):
    """The public methods and properties that a class defines itself, in the order of the source."""
    found = []
    for name, value in vars(cls).items():
        if name.startswith("_") or name == "extra_repr":
            continue
        if inspect.isfunction(value) or (isinstance(value, property) and inspect.getdoc(value)):
            found.append((name, value))
    return found


def document(module, name):
    """The section of a class or of a function."""
    obj = getattr(module, name)
    path = "%s.%s" % (home(module, name), name)
    out = ["## `%s`" % name, ""]
    if inspect.isclass(obj):
        if "__init__" in vars(obj):  # an interface has no arguments of its own
            out += ["```python", signature(path, obj), "```", ""]
        out += [markdown(inspect.getdoc(obj) or "", names_of(obj)), ""]
        parents = [base.__name__ for base in obj.__mro__[1:] if base.__module__.startswith("diffwarp")]
        own = members(obj)
        if parents:
            out += ["It has the methods of `%s`%s" % (parents[0], ", and these of its own or with something to add:" if own else "."), ""]
        for member, value in own:
            out += ["### `%s.%s`" % (name, member), ""]
            if isinstance(value, property):
                doc = inspect.getdoc(value) or ""
                out += ["A property." + (" " + markdown(doc) if doc else ""), ""]
            else:
                doc = inspect.getdoc(getattr(obj, member)) or ""
                out += ["```python", signature("%s.%s" % (name, member), value, drop_self=True), "```", ""]
                out += [markdown(doc, names_of(value, drop_self=True)), ""] if doc else []
    else:
        out += ["```python", signature(path, obj), "```", "", markdown(inspect.getdoc(obj) or "", names_of(obj)), ""]
    return out


def page(file, title, description, intro, modules):
    out = ["---", 'title: "%s"' % title, 'description: "%s"' % description, "---", ""]
    out += [NOTE, "", intro, ""]
    for module in modules:
        if len(modules) > 1 or inspect.getdoc(module):
            out += ["## The module `%s`" % module.__name__, "", markdown(inspect.getdoc(module) or "", values=False), ""]
        for name in module.__all__:
            out += document(module, name)
    (OUT / (file + ".md")).write_text("\n".join(out).rstrip() + "\n")


def index():
    out = ["---", 'title: "API reference"', 'description: "Every public class and function of diffwarp, generated from the docstrings of the library."', "---", ""]
    out += [NOTE, ""]
    out += [
        "Every public class and function of diffwarp %s, with its arguments. These pages are generated from the docstrings of the library, "
        "so they say what the code says. For an introduction, start with [Learn](../learn/what-is-a-warp/) or the [Quickstart](../guide/quickstart/)." % diffwarp.__version__,
        "",
    ]
    for file, title, _, _, modules in PAGES:
        out += ["## [%s](./%s/)" % (title, file), "", "| | |", "|---|---|"]
        for module in modules:
            for name in module.__all__:
                anchor = name.lower()
                out.append("| [`%s`](./%s/#%s) | %s |" % (name, file, anchor, summary(inspect.getdoc(getattr(module, name)) or "")))
        out.append("")
    (OUT / "index.md").write_text("\n".join(out).rstrip() + "\n")


def main():
    for entry in PAGES:
        page(*entry)
    index()
    listed = {name for _, _, _, _, modules in PAGES for module in modules for name in module.__all__}
    missing = [name for name in diffwarp.__all__ if name not in listed and not inspect.ismodule(getattr(diffwarp, name))]
    print("%d pages in %s; %d names" % (len(PAGES) + 1, OUT, len(listed)))
    if missing:
        print("in diffwarp.__all__ and on no page: %s" % ", ".join(missing))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
