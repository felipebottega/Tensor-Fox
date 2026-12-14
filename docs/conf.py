from datetime import date
from importlib.metadata import version as package_version
from importlib.metadata import PackageNotFoundError

project = "Tensor Fox"
author = "Felipe Bottega Diniz"
copyright = f"2019-{date.today().year}, {author}"
language = "en"

try:
    release = package_version("TensorFox")
except PackageNotFoundError:
    release = ""
version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.apidoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "myst_nb",
]

html_theme = "sphinx_rtd_theme"
html_title = "Tensor Fox Documentation"
html_static_path = ["_static"]
html_css_files = ["tensorfox.css"]
html_theme_options = {
    "navigation_depth": 3,
    "collapse_navigation": True,
    "sticky_navigation": True,
    "style_external_links": True,
    "style_nav_header_background": "#173c50",
}

autodoc_member_order = "bysource"
apidoc_modules = [
    {
        "path": "../modules/TensorFox",
        "destination": "api",
        "separate_modules": True,
    },
]

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
myst_enable_extensions = ["dollarmath", "amsmath"]
napoleon_custom_sections = [
    ("Inputs", "params_style"),
    ("Outputs", "returns_style"),
]

# Render the original repository notebooks with their saved outputs.
nb_execution_mode = "off"

# The repository tutorial directory is the canonical source. Only the
# generated documentation copies get normalized Markdown heading levels.
from pathlib import Path
from shutil import copy2
import json
import re


_HEADING = re.compile(r"^( {0,3})(#{1,6})(?=[ \t]|$)")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


def normalize_tutorial_headings(notebook):
    """Keep one document title and nest the remaining notebook headings."""
    title_seen = False
    section_offset = 0
    for cell in notebook["cells"]:
        if cell["cell_type"] != "markdown":
            continue
        source = cell["source"]
        lines = ("".join(source) if isinstance(source, list) else source).splitlines(keepends=True)
        fence = None
        for i, line in enumerate(lines):
            marker = _FENCE.match(line)
            if fence is not None:
                if (marker and marker[1][0] == fence[0]
                        and len(marker[1]) >= len(fence) and not marker[2].strip()):
                    fence = None
                continue
            if marker:
                fence = marker[1]
                continue
            heading = _HEADING.match(line)
            if not heading:
                continue
            level = len(heading[2])
            if not title_seen:
                if level != 1:
                    raise ValueError("A tutorial must start with a level-one heading.")
                title_seen = True
                continue
            if level == 1:
                section_offset = 1
            new_level = min(6, level + section_offset)
            if new_level != level:
                lines[i] = line[:heading.start(2)] + "#" * new_level + line[heading.end(2):]
        updated = "".join(lines)
        if updated != ("".join(source) if isinstance(source, list) else source):
            cell["source"] = lines if isinstance(source, list) else updated
    if not title_seen:
        raise ValueError("A tutorial must contain a level-one heading.")
    return notebook


def sync_tutorials(app, config):
    docs = Path(app.srcdir)
    source = docs.parent / "tutorial"
    target = docs / "tutorials"
    if source.is_dir():
        target.mkdir(exist_ok=True)
        for original in sorted(source.glob("*.ipynb")):
            notebook = json.loads(original.read_text(encoding="utf-8"))
            notebook = normalize_tutorial_headings(notebook)
            destination = target / original.name
            rendered = (json.dumps(notebook, ensure_ascii=False, indent=1) + "\n").encode("utf-8")
            if not destination.exists() or destination.read_bytes() != rendered:
                destination.write_bytes(rendered)
        for asset in source.iterdir():
            if asset.is_file() and asset.suffix != ".ipynb":
                destination = target / asset.name
                if not destination.exists() or destination.read_bytes() != asset.read_bytes():
                    copy2(asset, destination)


def setup(app):
    app.connect("config-inited", sync_tutorials)
