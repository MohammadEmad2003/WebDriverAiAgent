# utils/config.py
import os

# MCP server config
MCP_HOST = os.environ.get("MCP_HOST", "127.0.0.1")
MCP_PORT = int(os.environ.get("MCP_PORT", "8001"))
MCP_BASE = f"http://{MCP_HOST}:{MCP_PORT}"

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
MAX_STEPS = int(os.environ.get("MAX_STEPS", "30"))
