import sys
from pathlib import Path
from loguru import logger

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / "bot.log"

logger.remove()
logger.add(sys.stdout, level="INFO")
logger.add(LOG_FILE, rotation="10 MB", retention="5 days", level="DEBUG")

__all__ = ["logger"]
