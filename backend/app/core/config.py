from pathlib import Path
from pydantic_settings import BaseSettings


BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application configuration for Neural Network Tuner backend."""

    APP_NAME: str = "Neural Network Tuner"
    APP_VERSION: str = "0.1.0"
    API_PREFIX: str = "/api"
    DEBUG: bool = False

    BASE_DIR: Path = BACKEND_DIR
    UPLOAD_DIR: Path = BACKEND_DIR / "uploads"
    OPTIMIZED_DIR: Path = BACKEND_DIR / "optimized_models"
    REPORTS_DIR: Path = BACKEND_DIR / "reports"
    DATASETS_DIR: Path = BACKEND_DIR / "datasets"
    DATABASE_PATH: Path = BACKEND_DIR / "nntuner.db"

    MAX_UPLOAD_SIZE_MB: int = 500
    ALLOWED_EXTENSIONS: tuple[str, ...] = (".pt", ".pth")
    CORS_ORIGINS: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]

    model_config = {"env_file": ".env", "extra": "ignore"}

    def ensure_directories(self) -> None:
        """Ensure application-managed storage directories exist."""
        self.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        self.OPTIMIZED_DIR.mkdir(parents=True, exist_ok=True)
        self.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        self.DATASETS_DIR.mkdir(parents=True, exist_ok=True)


settings = Settings()
