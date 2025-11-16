# Logging Utilities
import logging
import os
import datetime


def setup_logger(log_dir="logs", log_level=logging.INFO):
    """
    Setup logging configuration with both console and run-specific log file.

    Args:
        log_dir : str
            Directory where log files will be stored.
        log_level : logging level
            Logging verbosity.
    """
    os.makedirs(log_dir, exist_ok=True)

    # Create unique filename with timestamp
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"app_{timestamp}.log")

    logger = logging.getLogger() 
    logger.setLevel(log_level)

    # Prevent duplicate handlers being attached
    if logger.hasHandlers():
        logger.handlers.clear()

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(log_level)
    console_format = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(name)s - %(message)s"
    )
    console_handler.setFormatter(console_format)

    # File handler (unique file for each run)
    file_handler = logging.FileHandler(log_file, mode="w")
    file_handler.setLevel(log_level)
    file_format = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(name)s - %(message)s"
    )
    file_handler.setFormatter(file_format)

    # Add handlers
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    logger.info(f"Logging initialized. Writing to {log_file}")

    return logger


# Initialize the global logger at import
logger = setup_logger()