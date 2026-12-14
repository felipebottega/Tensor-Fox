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
html_css_files = ["tensorfox.css", "sidebar.css"]
html_js_files = ["sidebar.js"]
html_theme_options = {
    "navigation_depth": 3,
    "collapse_navigation": False,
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

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "api/modules.rst"]
myst_enable_extensions = ["dollarmath", "amsmath"]
napoleon_custom_sections = [
    ("Inputs", "params_style"),
    ("Outputs", "returns_style"),
]

# Render the original repository notebooks with their saved outputs.
nb_execution_mode = "off"
