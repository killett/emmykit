"""logging_utils — extracted from univ_defs.py."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

from emmykit.paths_ensure import ensure_path

# A full log line. fallback_logging_config() gives it a date format without milliseconds; configure_logging() does not.
_LOG_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"

class MemoryHandler(logging.Handler):
    """A logging handler that stores logs in memory so the errors can be printed at the end."""

    def __init__(self, level: int = logging.ERROR) -> None:
        """Initialize the MemoryHandler with the specified logging level."""
        super().__init__(level)
        self.logs: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        """Capture the log record and store it in memory."""
        if record.levelno >= self.level:  # Only capture logs with the appropriate level
            try:
                self.logs.append(self.format(record))
            except Exception:  # e.g. a message whose arguments don't fit; report it like other handlers do.
                self.handleError(record)

class FlushingStreamHandler(logging.StreamHandler):
    """A logging handler that flushes the stream after emitting each log so the logs are immediately visible."""

    def emit(self, record: logging.LogRecord) -> None:
        """Emit a log record and immediately flush the stream."""
        # Call the original emit method to handle the logging
        super().emit(record)
        # Immediately flush the stream after emitting the log
        self.flush()

class MaxLevelFilter(logging.Filter):
    """A logging filter that only allows logs up to a certain level to pass through, so that error messages aren't printed multiple times."""

    def __init__(self, max_level: int) -> None:
        """Initialize the MaxLevelFilter with the specified maximum logging level."""
        super().__init__()
        self.max_level = max_level

    def filter(self, record: logging.LogRecord) -> bool:
        """Filter out log records above the maximum level."""
        return record.levelno <= self.max_level

def _level_number(log_level: int | str) -> int:
    """Return the number of a logging level given as a number or as a name in any case.

    Raises:
        ValueError: If no level has that name.
    """
    if isinstance(log_level, str):
        names = logging.getLevelNamesMapping()
        if log_level not in names and log_level.upper() in names:
            log_level = log_level.upper()
    return logging.Handler(log_level).level

def fallback_logging_config(log_level: int | str = logging.INFO, rawlog: bool = False) -> None:
    """
    Configure the root logger with a basic configuration if no handlers are set.
    Run this at the start of functions which might be run without first configuring logging.

    Args:
        log_level: The logging level to set, as a number or a name in any case. Defaults to logging.INFO.
        rawlog:    If True, use a simple log format without timestamps or levels.
    """
    if not logging.getLogger().handlers:
        log_level = _level_number(log_level)
        if not rawlog:  # Use a full logging format with timestamps and levels.
            logging.basicConfig(level=log_level,
                                format=_LOG_FORMAT,
                                datefmt="%Y-%m-%d %H:%M:%S")
        else:  # rawlog is True, so use a simple format without timestamps or levels.
            logging.basicConfig(level=log_level, format="%(message)s")

def _warn_about_ignored_settings(log_level: int, logdir: str | os.PathLike[str]) -> None:
    """Log a warning if a repeated configure_logging call asks for another level or folder than the ones in use."""
    root_logger = logging.getLogger()
    ignored: list[str] = []
    if log_level != root_logger.level:
        ignored.append(f"log_level {logging.getLevelName(log_level)} (it stays {logging.getLevelName(root_logger.level)})")
    if logdir:
        wanted = os.path.abspath(ensure_path(logdir))
        in_use = {os.path.dirname(handler.baseFilename) for handler in root_logger.handlers
                  if isinstance(handler, logging.FileHandler)}
        if wanted not in in_use:
            ignored.append(f"logdir '{wanted}'")
    if ignored:
        root_logger.warning("configure_logging(): logging is already configured, so these settings are ignored: %s", ", ".join(ignored))

def configure_logging(basename: str, log_level: int | str = logging.INFO,
                      rawlog: bool = False, logdir: str | os.PathLike[str] = "") -> MemoryHandler | None:
    """
    Configure logging to write to files and stdout/stderr, and return a MemoryHandler to capture ERROR logs for later (duplicate) printing.

    The files are named '.<basename>-log-<date>-<time>.out' and '.err', with '-1', '-2'...
    after the time if a run that started in the same second has taken the name.

    Only the first call in a program configures logging. A later one returns the same
    MemoryHandler, and logs a warning if it asks for another log_level or logdir. To change
    the level after the first call, use logging.getLogger().setLevel().

    Args:
        basename : Base name for the log files.
        log_level: Logging level, as a number or a name in any case (default: logging.INFO).
        rawlog   : If True, use a simple log format without timestamps or levels.
        logdir   : Directory to store log files. Defaults to './logs'.

    Returns:
        MemoryHandler instance capturing ERROR logs, or None if the log folder or files couldn't
        be created. A message is then printed. Logging stays as it was, or goes to the console
        only if it was not set up.

    Raises:
        ValueError: If log_level is a name that no level has. Nothing is changed in that case.
    """
    import datetime as dt
    import itertools

    root_logger = logging.getLogger()
    log_level   = _level_number(log_level)  # First, so that an unknown name changes nothing.

    # Check if logging is already configured by checking for any handlers
    if root_logger.hasHandlers():
        for handler in root_logger.handlers:
            if isinstance(handler, MemoryHandler):
                _warn_about_ignored_settings(log_level, logdir)
                return handler

    # Proceed with configuring logging if no MemoryHandler was found
    now      = dt.datetime.now()
    log_stem = f".{basename}-log-{now.strftime('%Y%m%d-%H%M%S')}"

    # File handlers for logging to files. Open both before touching the root
    # logger, so a failure leaves the existing configuration in place.
    debug_info_handler: logging.FileHandler | None = None
    try:
        if not logdir:  # Default to "logs" in the current working directory if no logdir is provided.
            logdir = Path.cwd().expanduser().resolve(strict=True) / "logs"
        else:
            logdir = ensure_path(logdir)
        logdir.mkdir(parents=True, exist_ok=True)

        log_base = log_stem
        for number in itertools.count(1):  # Another run may have started in the same second.
            log_info   = logdir / (log_base + ".out")
            log_errors = logdir / (log_base + ".err")
            try:
                log_info.touch(exist_ok=False)  # Claims the name; only one run can succeed.
                break
            except FileExistsError:
                log_base = f"{log_stem}-{number}"

        # UTF-8 with escapes can write any message, whatever the locale.
        debug_info_handler    = logging.FileHandler(log_info,   encoding="utf-8", errors="backslashreplace")
        debug_info_handler.setLevel(logging.DEBUG)
        warning_error_handler = logging.FileHandler(log_errors, encoding="utf-8", errors="backslashreplace")
        warning_error_handler.setLevel(logging.WARNING)
    except OSError as e:
        if debug_info_handler is not None:
            debug_info_handler.close()
        print(f"Failed to create log files: {e}", flush=True)
        fallback_logging_config(log_level, rawlog=rawlog)  # Does nothing if logging was already set up.
        return None

    root_logger.handlers = []  # Reset any existing handlers

    # Stream handler for stdout (everything lower than ERROR)
    console_handler_stdout = FlushingStreamHandler(stream=sys.stdout)
    console_handler_stdout.setLevel(logging.DEBUG)  # Set to lowest level
    console_handler_stdout.addFilter(MaxLevelFilter(logging.ERROR - 1))  # Highest

    # Stream handler for stderr (ERROR and above)
    console_handler_stderr = FlushingStreamHandler(stream=sys.stderr)
    console_handler_stderr.setLevel(logging.ERROR)  # Only logs ERROR and higher to stderr

    memory_handler = MemoryHandler(level=logging.ERROR)  # Only capture ERROR level logs

    # Define the formatter based on the rawlog parameter
    if rawlog:
        log_format = logging.Formatter("%(message)s")
    else:
        log_format = logging.Formatter(_LOG_FORMAT)

    debug_info_handler.setFormatter(    log_format)
    warning_error_handler.setFormatter( log_format)
    console_handler_stdout.setFormatter(log_format)
    console_handler_stderr.setFormatter(log_format)
    memory_handler.setFormatter(        log_format)

    root_logger.setLevel(log_level)
    root_logger.addHandler(debug_info_handler)
    root_logger.addHandler(warning_error_handler)
    root_logger.addHandler(console_handler_stdout)
    root_logger.addHandler(console_handler_stderr)
    root_logger.addHandler(memory_handler)
    if not rawlog: root_logger.info("Logging to '%s' and '%s' with level %s", log_info, log_errors, logging.getLevelName(root_logger.level))

    return memory_handler

def print_all_errors(memory_handler: MemoryHandler | None,
                     rawlog: bool = False) -> None:
    """Print all the captured error messages. Prints nothing for None, which configure_logging returns if it couldn't create its files."""
    if memory_handler is not None and memory_handler.logs and not rawlog:
        print("\n******************************\n"
              "******************************\n"
              "All Error messages from above:")
        for log in memory_handler.logs:
            print(log)

def return_method_name(levels_up: int = 1) -> str:
    """
    Return the caller's qualified method/function name.

    - For instance methods: ClassName.method
    - For classmethods:     ClassName.method
    - For staticmethods:    ClassName.method (via co_qualname)
    - For functions:        function

    Args:
        levels_up: How many frames up to inspect (1 = caller). If greater than
                   the stack depth, the highest available frame is used.

    Returns:
        The current method name as a string, formatted as 'ClassName.method' or 'function'.

    Raises:
        None: This function does not raise exceptions, but it may log warnings
              if sys._getframe or inspect fails.
    """
    fallback_logging_config()
    try:
        levels = int(levels_up)
    except Exception as e:
        logging.warning("return_method_name(): levels_up argument is not an integer: %s", levels_up, exc_info=e)
        levels = 1
    if levels < 1:
        levels = 1
    name = "<unknown>"
    fr   = None
    # Try sys._getframe first
    try:
        fr = sys._getframe(levels)  # Get the frame at the specified level
    except Exception as e1:
        logging.warning("return_method_name(): sys._getframe(%s) failed. Falling back to inspect...", levels, exc_info=e1)
        try:
            import inspect
            frame = inspect.currentframe()
            try:
                fr = frame
                climbed = 0
                for _ in range(levels):
                    if fr is None or fr.f_back is None:
                        break
                    fr = fr.f_back
                    climbed += 1
                if climbed < levels:
                    if logging.getLogger().isEnabledFor(logging.DEBUG): logging.debug("return_method_name(): truncated at top of stack (requested levels_up=%s but only climbed=%s)", levels, climbed)
            finally:
                if frame is not None:
                    try:
                        frame.clear()
                    except Exception as e:
                        if logging.getLogger().isEnabledFor(logging.DEBUG): logging.debug(
                            "Failed to clear frame: %s", e
                        )
                    del frame
        except Exception as e2:
            logging.warning("return_method_name(): inspect fallback failed", exc_info=e2)
            fr = None
    if fr is not None:
        # co_qualname gives 'Class.method' (or 'outer.<locals>.inner'); drop
        # every '.<locals>.' from it.
        name = fr.f_code.co_qualname.replace(".<locals>.", ".")
    else:
        logging.warning("return_method_name(): no frame available.")
    if fr is not None:
        if name == "<module>":
            mod = fr.f_globals.get("__name__")
            if isinstance(mod, str) and mod:
                name = mod
    fr = None  # Clear the frame reference to free memory.
    return name
