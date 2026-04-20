"""
logging_config.py
-----------------
Configure structlog for structured JSON logging.
JSON logs are required for Azure Monitor / Application Insights to parse
log entries automatically into queryable fields.

AI-103 exam tip: Azure Monitor ingests structured logs from App Service
via Application Insights. Structured (JSON) > plain text for observability.

Call configure_logging() once at app startup (in api/main.py lifespan).
"""

import logging
import sys

import structlog

from config.settings import settings


def configure_logging() -> None:
    """Set up structlog with JSON output for production, pretty output for local dev."""
    log_level = getattr(logging, settings.log_level.upper(), logging.INFO)

    shared_processors = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
    ]

    if sys.stderr.isatty():
        # Local development: colourful, human-readable output
        renderer = structlog.dev.ConsoleRenderer()
    else:
        # Production (App Service / container): JSON for Azure Monitor
        renderer = structlog.processors.JSONRenderer()

    structlog.configure(
        processors=[*shared_processors, structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[structlog.stdlib.ProcessorFormatter.remove_processors_meta, renderer],
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.addHandler(handler)
    root_logger.setLevel(log_level)

    # Quieten noisy Azure SDK loggers in production
    for noisy in ("azure.core", "azure.identity", "httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)