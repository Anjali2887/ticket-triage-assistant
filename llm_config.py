"""Chapter 7: still the one place to choose models, now from environment variables.
On your laptop nothing changes: with no settings it uses Ollama, exactly as before.
On the server, set LLM_PROVIDER=openai and the keys below. Secrets live in the host's
settings or a local .env file, never in git.
"""
import os

PROVIDER = os.getenv("LLM_PROVIDER", "ollama")       # "ollama" (laptop) or "openai" (hosted)

# Laptop: Ollama, llama3.2 on the CPU (num_gpu 0 avoids the garbled graphics-chip output).
MODEL = "llama3.2"
OPTIONS = {"num_gpu": 0}
EMBED_MODEL = "nomic-embed-text"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")

# Server: any provider with an OpenAI-compatible API. The chat and the embeddings
# can come from different providers, because one of them may not offer both.
CHAT_BASE_URL = os.getenv("CHAT_BASE_URL", "https://api.groq.com/openai/v1")
CHAT_MODEL = os.getenv("CHAT_MODEL", "openai/gpt-oss-20b")
CHAT_API_KEY = os.getenv("CHAT_API_KEY", "")
EMBED_BASE_URL = os.getenv("EMBED_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai")
EMBED_API_MODEL = os.getenv("EMBED_API_MODEL", "gemini-embedding-001")
EMBED_API_KEY = os.getenv("EMBED_API_KEY", "")
