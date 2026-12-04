"""Errors shared across the package."""

from __future__ import annotations

__all__ = ["MissingExtra"]


class MissingExtra(RuntimeError):
    """Raised when an optional dependency is needed and not installed."""

    def __init__(self, package: str, extra: str) -> None:
        self.package = package
        self.extra = extra
        super().__init__(
            f"'{package}' is not installed. Install it with: pip install \"neurovisnn[{extra}]\""
        )
