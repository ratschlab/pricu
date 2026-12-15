"""Sphinx configuration for the pricu documentation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "_ext"))

import pricu  # noqa: E402

project = "pricu"
release = pricu.__version__
version = release

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "pricu_docs",
]
exclude_patterns = ["_build", "**.ipynb_checkpoints"]

myst_heading_anchors = 3

# pricu_docs copies notebooks to _examples/ so Sphinx can display stored outputs
# without executing notebooks or requiring data or network access.
nb_execution_mode = "off"

autodoc_default_options = {"members": True}
autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_preserve_defaults = True
autodoc_typehints_description_target = "documented"
add_module_names = False
python_use_unqualified_type_names = True
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_use_rtype = False

html_theme = "furo"
html_title = f"pricu {release}"
html_logo = "_static/logo/pricu-mark.svg"
html_static_path = ["_static"]
html_css_files = ["pricu.css"]
