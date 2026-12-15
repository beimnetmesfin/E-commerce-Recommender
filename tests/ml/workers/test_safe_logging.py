import logging

from bamo.ml.workers.safe_logging import log_safe_exception


def test_safe_logging_preserves_context_and_exception_type(caplog):
    logger = logging.getLogger("bamo.test.safe_logging")

    with caplog.at_level(logging.ERROR, logger=logger.name):
        log_safe_exception(
            logger,
            logging.ERROR,
            "Index sync failed for job %s.",
            "job-123",
            error=RuntimeError("Simulated failure"),
        )

    assert "job-123" in caplog.text
    assert "RuntimeError" in caplog.text
    assert "Simulated failure" not in caplog.text
    assert "Traceback" not in caplog.text


def test_safe_logging_does_not_expose_exception_secrets(caplog):
    logger = logging.getLogger("bamo.test.safe_logging")

    secret = "SENSITIVE-TEST-SECRET-92841"

    with caplog.at_level(logging.ERROR, logger=logger.name):
        log_safe_exception(
            logger,
            logging.ERROR,
            "Database operation failed for tenant %s.",
            "tenant-123",
            error=RuntimeError(f"connection password={secret}"),
        )

    assert "tenant-123" in caplog.text
    assert "RuntimeError" in caplog.text
    assert secret not in caplog.text
    assert "password=" not in caplog.text
