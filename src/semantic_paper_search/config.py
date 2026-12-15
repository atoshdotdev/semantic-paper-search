from typing import Self

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    postgres_host: str = "127.0.0.1"
    postgres_port: int = 5432
    postgres_db: str = "semantic_paper_search"
    postgres_user: str = "semantic_paper_search"
    postgres_password: SecretStr

    @classmethod
    def from_env(cls) -> Self:
        """Let BaseSettings resolve required fields from the environment and .env."""
        return cls.model_validate({})

    @property
    def database_url(self) -> URL:
        return URL.create(
            "postgresql+psycopg",
            username=self.postgres_user,
            password=self.postgres_password.get_secret_value(),
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        )
