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

# The repository tutorial directory is the canonical source. Keep the
# documentation copies in sync without modifying the original notebooks.
from pathlib import Path
from shutil import copy2

def sync_tutorials(app, config):
    docs = Path(app.srcdir)
    source = docs.parent / "tutorial"
    target = docs / "tutorials"
    if source.is_dir():
        target.mkdir(exist_ok=True)
        for notebook in target.glob("*.ipynb"):
            original = source / notebook.name
            if original.is_file() and original.read_bytes() != notebook.read_bytes():
                copy2(original, notebook)
        for asset in source.iterdir():
            if asset.is_file() and asset.suffix != ".ipynb":
                destination = target / asset.name
                if not destination.exists() or destination.read_bytes() != asset.read_bytes():
                    copy2(asset, destination)

def setup(app):
    app.connect("config-inited", sync_tutorials)
