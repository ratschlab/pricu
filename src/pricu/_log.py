"""Logging for pricu.

The ``pricu`` logger uses a ``NullHandler`` by default. ``setup_logging()``
adds a readable stderr handler for interactive use. ``_output()`` logs
messages and can print them to stderr when no handler would display them.
"""

from __future__ import annotations

import logging
import sys

# A library's logger gets a NullHandler; the application configures output.
logging.getLogger("pricu").addHandler(logging.NullHandler())


def _has_real_handler() -> bool:
    """Check for an output handler to avoid duplicating a logged message.

    Returns:
        True if the ``pricu`` logger or a parent reached by propagation has
        a handler other than ``NullHandler``.
    """
    logger = logging.getLogger("pricu")
    while logger:
        for handler in logger.handlers:
            if not isinstance(handler, logging.NullHandler):
                return True
        if not logger.propagate:
            break
        logger = logger.parent  # type: ignore[assignment]
    return False


def setup_logging(level: int = logging.INFO) -> None:
    """Configure the ``pricu`` logger with a simple stderr handler.

    Repeated calls reuse the existing stream handler.

    Args:
        level: Logging level (default: INFO).

    Example:
        >>> import pricu
        >>> pricu.setup_logging()
        >>> pricu.import_src("miiv_demo")  # now you see progress messages
    """
    pricu_logger = logging.getLogger("pricu")

    # Check if a non-NullHandler StreamHandler already exists
    for handler in pricu_logger.handlers:
        if isinstance(handler, logging.StreamHandler) and not isinstance(
            handler, logging.NullHandler
        ):
            # Already configured
            pricu_logger.setLevel(level)
            return

    # Add new handler
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(message)s"))
    pricu_logger.addHandler(handler)
    pricu_logger.setLevel(level)


def _output(message: str, *, verbose: bool = True) -> None:
    """Log a user-facing message at ``INFO``.

    Args:
        message: Message to output.
        verbose: If true, also print to stderr when no logging handler would
            display the message.
    """
    logging.getLogger("pricu").info(message)
    if verbose and not _has_real_handler():
        print(message, file=sys.stderr)
