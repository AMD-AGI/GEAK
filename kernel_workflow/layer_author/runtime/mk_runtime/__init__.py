"""Shared monokernel runtime.

``abi`` is pure Python. ``device`` needs FlyDSL and ``host`` needs torch; import
them explicitly so CPU-only tooling can use the layout without either.
"""

from . import abi  # noqa: F401
