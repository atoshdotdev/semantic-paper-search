from typing import Literal

from pydantic import BaseModel

Neo4jStatus = Literal["ok", "unavailable"]
OllamaStatus = Literal["ok", "model_missing", "unavailable"]


class GraphRAGStatus(BaseModel):
    neo4j: Neo4jStatus
    ollama: OllamaStatus
    model: str
