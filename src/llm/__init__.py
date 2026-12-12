"""Entrypoint for the local Private LLM Workspace."""

import uvicorn


def main() -> None:
    uvicorn.run("llm.app:app", host="127.0.0.1", port=8787, reload=False)
