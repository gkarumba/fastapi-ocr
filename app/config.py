from functools import (
    lru_cache,
)  # A memory trick: "remember answers so you don't recalculate"
from typing import (
    List,
    Optional,
)  # Type hints: labels telling Python "this variable should be a list"

from pydantic import (
    Field,
    PostgresDsn,
    RedisDsn,
    field_validator,
)  # Tools to validate settings
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
)  # The framework for our control panel


class Settings(BaseSettings):  # Creating our control panel class
    model_config = SettingsConfigDict(
        env_file=".env",  # "Read settings from a file named .env"
        env_file_encoding="utf-8",  # "The file uses UTF-8 text encoding"
        extra="ignore",  # "If there are extra settings I don't recognize, ignore them"
    )
    # Application
    app_name: str = "OCR Service"  # str = text/string. Default name if not specified
    debug: bool = False  # bool = True/False switch. False = production mode
    environment: str = "production"
    # Security
    secret_key: str = Field(
        ..., min_length=32
    )  # ... means "required". Field adds rules
    algorithm: str = "HS256"  # How we encrypt passwords (like a lock type)
    access_token_expire_minutes: int = 30  # Login expires after 30 minutes
    # Database
    database_url: PostgresDsn  # PostgresDsn = special label saying "this must be a PostgreSQL URL"
    async_database_url: Optional[PostgresDsn] = (
        None  # Optional = "might exist, might not"
    )
    # Redis & Celery
    redis_url: (
        RedisDsn  # Redis = "Remote Dictionary Server" (super fast memory storage)
    )
    celery_broker_url: str = Field(
        alias="redis_url"
    )  # alias = "use the same value as redis_url"
    celery_result_backend: str = Field(alias="redis_url")
    # OCR
    tesseract_cmd: Optional[str] = (
        None  # Path to Tesseract program (if not in default location)
    )
    ocr_languages: List[str] = Field(default=["eng"])  # List[str] = list of text items
    ocr_dpi: int = Field(
        default=300, ge=72, le=2400
    )  # ge = greater/equal, le = less/equal
    max_file_size: int = Field(default=10 * 1024 * 1024)  # 10MB in bytes
    # Storage
    storage_bucket: str = "documents"  # Like a folder name in cloud storage
    storage_endpoint: Optional[str] = None  # Where the storage server lives
    storage_access_key: Optional[str] = None  # Username for storage
    storage_secret_key: Optional[str] = None  # Password for storage
    # Rate Limiting
    rate_limit_requests: int = 100  # Allow 100 requests...
    rate_limit_window: int = 60  # ...per 60 seconds (per minute)

    @field_validator(
        "async_database_url", mode="before"
    )  # Decorator = "run this function before saving"
    @classmethod  # This function belongs to the class, not an instance
    def assemble_async_db_url(cls, v: Optional[str], info) -> str:
        """
        This function automatically creates the async URL from the regular URL.

        Regular:  postgresql://user:pass@host/db
        Async:    postgresql+asyncpg://user:pass@host/db

        The '+asyncpg' part tells Python to use an async driver.
        """
        if isinstance(
            v, str
        ):  # isinstance = "check what type this is". If it's already text, use it
            return v
        # Convert sync URL to async
        sync_url = str(info.data.get("database_url"))  # Get the regular database URL
        return sync_url.replace(
            "postgresql://", "postgresql+asyncpg://"
        )  # Text replacement


@lru_cache()  # Least Recently Used cache = "remember this result, don't recalculate"
def get_settings() -> Settings:
    return Settings()
