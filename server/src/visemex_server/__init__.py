"""VisemeX-AI server package entry point."""

import os

import uvicorn

from visemex_server.app import app

__all__ = ["app", "main"]


def main() -> None:
    """Run the FastAPI server via Uvicorn."""
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    reload_enabled = os.getenv("RELOAD", "false").lower() == "true"
    uvicorn.run("visemex_server.app:app", host=host, port=port, reload=reload_enabled)
