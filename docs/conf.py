project = "Tensor Fox"
author = "Felipe Bottega Diniz"
language = "en"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.apidoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "myst_parser",
]

html_theme = "sphinx_rtd_theme"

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