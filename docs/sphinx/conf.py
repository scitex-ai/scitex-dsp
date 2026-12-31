"""Sphinx configuration for scitex-dsp."""

import sys
import tomllib
from pathlib import Path

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "src"))

project = "scitex-dsp"
copyright = "2026, Yusuke Watanabe"
release = tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"]

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_rtd_theme",
    "myst_parser",
    "sphinx_copybutton",
    "sphinx_autodoc_typehints",
]

autodoc_default_options = {
    "members": True,
    "member-order": "bysource",
    "undoc-members": True,
    "private-members": False,
    "exclude-members": "__weakref__,__init__,__dict__,__module__",
}

# Heavy/optional deps mocked so RTD can build without installing them and so
# autodoc documents signatures without paying the import cost (parity with the
# sibling scitex-io docs config). The PEP 562 lazy ``__getattr__`` still
# resolves each public name for its docstring; the mock only stands in for the
# heavy modules those functions import internally.
autodoc_mock_imports = [
    "torch",
    "scipy",
    "pandas",
    "mne",
    "matplotlib",
    "sounddevice",
    "tensorpac",
    "sktime",
    "scitex_decorators",
    "scitex_math",
    "scitex_nn",
    "scitex_gen",
]

autosummary_generate = True

napoleon_google_docstring = True
napoleon_numpy_docstring = True

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "torch": ("https://pytorch.org/docs/stable/", None),
}
