"""Configuration management for SAGE 2.0."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    groq_api_key: str = ""
    sage_llm_model: str = "llama-3.1-8b-instant"
    sage_vision_model: str = "meta-llama/llama-4-scout-17b-16e-instruct"
    sage_llm_timeout: int = 30
    sage_embed_model: str = "all-MiniLM-L6-v2"

    sage_weight_sbert: float = 0.20
    sage_weight_keypoint: float = 0.25
    sage_weight_llm: float = 0.55

    sage_keypoint_threshold: float = 0.52
    sage_disagreement_threshold: float = 0.25
    sage_low_ocr_conf_threshold: float = 0.55

    sage_data_dir: Path = Path("./data")
    sage_models_dir: Path = Path("./models")

    def ensure_dirs(self) -> None:
        """Create required runtime directories if they do not exist."""
        subdirs = [
            self.sage_data_dir,
            self.sage_data_dir / "uploads" / "question_papers",
            self.sage_data_dir / "uploads" / "answer_sheets",
            self.sage_data_dir / "processed",
            self.sage_data_dir / "reports",
            self.sage_data_dir / "exports",
            self.sage_models_dir,
        ]
        for path in subdirs:
            path.mkdir(parents=True, exist_ok=True)


settings = Settings()
