
import os
from dataclasses import dataclass

from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class Settings:
    app_env: str
    log_level: str
    admin_api_token: str | None


def get_settings() -> Settings:
    """Read application settings from environment variables."""

    return Settings(
        app_env=os.getenv("APP_ENV", "development"),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
        admin_api_token=os.getenv("ADMIN_API_TOKEN"),
    )
