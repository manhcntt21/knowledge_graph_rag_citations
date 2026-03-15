"""
Ollama client factory.

Centralises client creation so every module shares the same configured
instance instead of each file reading the environment variable independently.
"""

import os

from ollama import Client as OllamaClient
from openai import OpenAI as VllmClient

_client: OllamaClient | None = None
_vllm_client: VllmClient | None = None


def get_ollama_client() -> OllamaClient:
    """
    Return a module-level singleton Ollama client.

    The host is read from the OLLAMA_HOST environment variable,
    defaulting to http://localhost:11434.
    """
    global _client
    if _client is None:
        host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        _client = OllamaClient(host=host)
    return _client


def get_vllm_client() -> VllmClient:
    """
    Return a singleton OpenAI client trỏ vào vLLM server.
    vLLM expose OpenAI-compatible API tại /v1.

    Đọc từ env:
        VLLM_HOST: URL của vLLM server, mặc định http://localhost:8000
        VLLM_API_KEY: API key nếu vLLM có bật auth, mặc định "EMPTY"
    """
    global _vllm_client
    if _vllm_client is None:
        host    = os.environ.get("VLLM_HOST", "http://localhost:8000")
        api_key = os.environ.get("VLLM_API_KEY", "EMPTY")
        _vllm_client = VllmClient(base_url=f"{host}/v1", api_key=api_key)
    return _vllm_client