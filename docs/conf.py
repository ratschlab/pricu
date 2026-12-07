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

# The notebooks in ../examples are copied to _examples/ by pricu_docs and shown with
# their stored outputs; they are never run here, so the build needs no data or network.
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
