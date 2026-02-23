"""
Structured Logging Configuration
Outputs JSON-formatted logs compatible with Elasticsearch/ELK stack ingestion.
"""

import logging
import json
import datetime
import traceback
import os


class JSONFormatter(logging.Formatter):
    """
    Custom JSON formatter for structured logging.
    Produces log records as single-line JSON objects for Elasticsearch ingestion.
    """

    def __init__(self, service_name="intent-classification-service"):
        super().__init__()
        self.service_name = service_name

    def format(self, record):
        log_entry = {
            "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "service": self.service_name,
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
            "pid": record.process,
            "thread": record.threadName,
        }

        # Add exception info if present
        if record.exc_info and record.exc_info[0] is not None:
            log_entry["exception"] = {
                "type": record.exc_info[0].__name__,
                "message": str(record.exc_info[1]),
                "traceback": traceback.format_exception(*record.exc_info),
            }

        # Add any extra fields passed via the `extra` parameter
        reserved_keys = {
            "name", "msg", "args", "created", "filename", "funcName",
            "levelname", "levelno", "lineno", "module", "msecs", "message",
            "pathname", "process", "processName", "relativeCreated",
            "stack_info", "thread", "threadName", "exc_info", "exc_text",
        }
        for key, value in record.__dict__.items():
            if key not in reserved_keys and not key.startswith("_"):
                log_entry[key] = value

        return json.dumps(log_entry, default=str)


def setup_logging(log_level=None):
    """
    Configure application-wide logging with JSON output.

    Args:
        log_level: Logging level string (DEBUG, INFO, WARNING, ERROR).
    """
    level = getattr(logging, (log_level or os.environ.get("LOG_LEVEL", "INFO")).upper())

    # Root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # Clear existing handlers
    root_logger.handlers = []

    # Console handler with JSON formatting
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(JSONFormatter())
    root_logger.addHandler(console_handler)

    # Suppress noisy third-party loggers
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("elasticsearch").setLevel(logging.WARNING)
    logging.getLogger("werkzeug").setLevel(logging.WARNING)

    return root_logger


def get_logger(name):
    """
    Get a named logger instance.

    Args:
        name: Logger name (typically __name__ of the calling module).

    Returns:
        logging.Logger: Configured logger instance.
    """
    return logging.getLogger(name)