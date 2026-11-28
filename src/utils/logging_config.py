import logging

from pathlib import Path
from datetime import datetime


def setup_logging():

    project_root = Path(__file__).resolve().parents[2]

    log_dir = project_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    log_file = log_dir / f"rag_{timestamp}.log"

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | "
        "%(name)s | %(message)s"
    )

    # Save all diagnostic information to a file.
    file_handler = logging.FileHandler(
        log_file,
        encoding="utf-8"
    )

    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    # Display only warnings and errors in the terminal.
    console_handler = logging.StreamHandler()

    console_handler.setLevel(logging.WARNING)
    console_handler.setFormatter(formatter)

    logging.basicConfig(
        level=logging.DEBUG,
        handlers=[
            file_handler,
            console_handler
        ],
        force=True
    )

    # Reduce logging from external libraries.
    for library in [
        "httpx",
        "httpcore",
        "openai",
        "urllib3",
        "sqlalchemy"
    ]:
        logging.getLogger(library).setLevel(
            logging.WARNING
        )

    return log_file