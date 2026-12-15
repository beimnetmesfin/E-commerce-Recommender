import logging


def log_safe_exception(
    logger: logging.Logger,
    level: int,
    message: str,
    *args: object,
    error: Exception,
) -> None:
    """
    Log an exception without exposing its message or traceback.

    Operational context is retained through the supplied message and
    arguments. Only the exception class name is recorded.
    """

    logger.log(
        level,
        "%s Exception type: %s",
        message % args if args else message,
        type(error).__name__,
    )
