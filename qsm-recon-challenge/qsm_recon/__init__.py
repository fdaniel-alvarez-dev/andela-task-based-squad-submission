"""Repository-root import shim for the solver package.

The implementation lives in ``solution/qsm_recon`` so it is included with the
challenge entrypoint. This shim lets ``python3 -m qsm_recon.cli`` work from the
repository root before package installation.
"""

from __future__ import annotations

from pathlib import Path

_impl = Path(__file__).resolve().parents[1] / "solution" / "qsm_recon"
__path__ = [str(_impl), *__path__]

try:
    from . import __version__  # type: ignore  # noqa: F401
except Exception:
    __version__ = "1.0.0"
