import os
from datetime import date
from html import escape
from pathlib import Path
from urllib.parse import quote
import json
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
    "sphinx_copybutton",
]

html_theme = "sphinx_rtd_theme"
html_title = "Tensor Fox Documentation"
html_logo = "_static/fox.png"
html_favicon = "_static/fox.ico"
html_baseurl = (os.environ.get("READTHEDOCS_CANONICAL_URL") or
                "https://tensor-fox.readthedocs.io/en/latest/").rstrip("/") + "/"
html_static_path = ["_static"]
html_css_files = ["tensorfox.css", "sidebar.css", "quality.css"]
html_js_files = ["sidebar.js", "api-search.js"]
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

# Copy runnable code without line numbers, console prompts or notebook outputs.
copybutton_selector = "div.highlight pre:not(.cell_output pre), pre.literal-block:not(.cell_output pre)"
copybutton_exclude = ".linenos, .gp, .go"


# Build the symbol index from the documented Python domain, not source guesses.
def write_api_index(app, exception):
    if exception is not None or app.builder.format != "html":
        return
    objects = []
    for name, display, kind, docname, anchor, priority in app.env.get_domain("py").get_objects():
        if kind not in {"function", "method", "class", "exception", "attribute", "data", "property", "module"}:
            continue
        if not name.startswith("TensorFox") or docname not in app.env.found_docs:
            continue
        uri = app.builder.get_target_uri(docname)
        if anchor:
            uri += "#" + quote(anchor, safe=".-_~")
        objects.append({"name": name, "kind": kind, "url": uri})
    objects.sort(key=lambda obj: (obj["name"].casefold(), obj["url"]))
    path = Path(app.outdir) / "_static" / "api-symbols.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(objects, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


# Descriptions for search engine snippets and link previews.
DESCRIPTIONS = {
    "index": "Tensor Fox is a Python library for canonical polyadic decomposition (CPD), multilinear algebra, tensor compression and dense, sparse and disk-backed tensors.",
    "installation": "Install Tensor Fox with pip and configure its scientific Python environment and optional MKL backend.",
    "quickstart": "Compute your first canonical polyadic decomposition with Tensor Fox and reconstruct a tensor from its factor matrices.",
    "mathematics": "Mathematical foundations of tensor rank, canonical polyadic decomposition, multilinear multiplication, MLSVD and tensor train decomposition.",
    "algorithms": "Learn how Tensor Fox computes a CPD with tensor compression, damped Gauss-Newton, ALS and CPD-TTD.",
    "options": "Configure Tensor Fox solver options, initialization, stopping tolerances and inner algorithms.",
    "compression": "Learn tensor compression with the multilinear singular value decomposition (MLSVD) and choose core dimensions.",
    "sparse": "Represent and decompose sparse tensors using coordinate-value data with Tensor Fox.",
    "out_of_core": "Compute tensor decompositions with disk-backed sparse tensors, memory maps and memory-aware compression.",
    "diagnostics": "Estimate tensor rank, evaluate CPD errors and lower bounds, and investigate numerical conditioning.",
    "learning": "Explore CPD- and MLSVD-based classification models with Tensor Fox.",
    "examples": "Practical Tensor Fox examples for separable function approximation, image approximation and higher-order tensors.",
    "benchmarks": "Compare historical Tensor Fox benchmark results and learn how to measure CPD accuracy and runtime reproducibly.",
    "troubleshooting": "Troubleshoot installation, convergence, numerical accuracy and memory problems in Tensor Fox.",
    "api_guide": "Find the appropriate Tensor Fox Python function for decomposition, compression, conversion and numerical analysis.",
    "api/TensorFox": "Complete Tensor Fox Python API reference, with module documentation, function signatures and docstrings.",
    "references": "Scientific references and citation information for Tensor Fox and tensor decomposition algorithms.",
    "tutorials/index": "Read the twelve original Tensor Fox tutorials in order, from first steps to disk-backed sparse tensors.",
}


def add_page_metadata(app, pagename, templatename, context, doctree):
    if app.builder.format != "html" or doctree is None:
        return
    from docutils import nodes
    from markupsafe import Markup
    title_node = app.env.titles.get(pagename)
    title = title_node.astext() if title_node is not None else pagename
    description = DESCRIPTIONS.get(pagename)
    if description is None and pagename.startswith("api/"):
        description = f"Python API reference for {pagename.rsplit('/', 1)[-1]}, with function signatures and documentation in Tensor Fox."
    if description is None and pagename.startswith("tutorials/"):
        description = f"Tensor Fox tutorial: {title}. Learn with the original Python notebook, explanations and saved examples."
    if description is None:
        for paragraph in doctree.findall(nodes.paragraph):
            text = " ".join(paragraph.astext().split())
            if len(text) >= 40:
                description = text
                break
    if not description:
        description = f"{title} in the Tensor Fox documentation."
    if len(description) > 160:
        description = description[:157].rsplit(" ", 1)[0] + "..."
    tags = str(context.get("metatags", ""))
    if 'name="description"' not in tags and "name='description'" not in tags:
        tags += f'\n<meta name="description" content="{escape(description, quote=True)}">'
    for prop, content in {
        "og:type": "website",
        "og:site_name": "Tensor Fox",
        "og:title": f"{title} | Tensor Fox",
        "og:description": description,
        "og:url": context.get("pageurl"),
    }.items():
        if content and f'property="{prop}"' not in tags:
            tags += f'\n<meta property="{prop}" content="{escape(str(content), quote=True)}">'
    context["metatags"] = Markup(tags)


def setup(app):
    app.connect("build-finished", write_api_index)
    app.connect("html-page-context", add_page_metadata)
