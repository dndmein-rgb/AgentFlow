from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    gemini_api_key: SecretStr
    gemini_model: str = "gemini-2.5-flash"


def load_settings() -> Settings:
    # pydantic-settings fills gemini_api_key from the environment at runtime;
    # pyright doesn't model that, so the call looks like a missing argument.
    return Settings()  # pyright: ignore[reportCallIssue]
