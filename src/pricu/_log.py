"""Logging utilities for pricu.

As a library, pricu attaches a NullHandler to the 'pricu' logger, so users who
do not configure logging see no output from it.

setup_logging() adds a readable stderr handler for interactive use.
_output() logs a message and, if no handler would show it, can also print it.
"""

from __future__ import annotations

import logging
import sys

# A library's logger gets a NullHandler; the application configures output.
logging.getLogger("pricu").addHandler(logging.NullHandler())


def _has_real_handler() -> bool:
    """Check if 'pricu' logger has any non-NullHandler configured.

    Walks up the logger hierarchy checking for real handlers. This prevents
    duplicate output when both logging and print() would show the same message.

    Returns:
        True if a real handler exists (via pricu logger or parent propagation).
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
    """Configure the 'pricu' logger for interactive use.

    Adds a StreamHandler to stderr with a simple message format.
    Safe to call multiple times (idempotent).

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
    """Emit a user-facing message without duplicate output.

    Always logs at INFO level (goes to configured handlers or NullHandler).
    When verbose=True AND no real handler is configured, prints to stderr
    for guaranteed visibility. This avoids double messages when logging is set up.

    Args:
        message: Message to output.
        verbose: If True and no logging handler configured, print to stderr.
    """
    logging.getLogger("pricu").info(message)
    if verbose and not _has_real_handler():
        print(message, file=sys.stderr)
