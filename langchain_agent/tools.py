# langchain_agent/tools.py
"""
LangChain-style tools that wrap MCP HTTP API.
Each tool is a thin wrapper that calls the MCP server and returns structured results.
"""

import requests
from typing import Dict, Any, Optional
from utils.config import MCP_BASE
from utils.logger import get_logger

logger = get_logger("tools")


def _post(path: str, data: Dict[str, Any]) -> Dict[str, Any]:
    url = f"{MCP_BASE.rstrip('/')}{path}"
    logger.info("POST %s -> %s", url, data)
    try:
        r = requests.post(url, json=data, timeout=30)
        r.raise_for_status()
        # Expect JSON success payload; return it
        return r.json()
    except requests.exceptions.HTTPError as e:
        # HTTP error (500, 404, etc.) — return structured error for agent to handle
        text = ""
        try:
            text = r.text
        except Exception:
            text = str(e)
        logger.error("HTTP error POST %s: %s", url, text[:1000])
        return {"error": "http_error", "status_code": getattr(r, "status_code", None), "text": text}
    except requests.exceptions.RequestException as e:
        # Network/timeout/etc.
        logger.error("Network error POST %s: %s", url, str(e))
        return {"error": "network_error", "text": str(e)}


def _get(path: str) -> Dict[str, Any]:
    url = f"{MCP_BASE.rstrip('/')}{path}"
    logger.info("GET %s", url)
    try:
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.HTTPError as e:
        text = ""
        try:
            text = r.text
        except Exception:
            text = str(e)
        logger.error("HTTP error GET %s: %s", url, text[:1000])
        return {"error": "http_error", "status_code": getattr(r, "status_code", None), "text": text}
    except requests.exceptions.RequestException as e:
        logger.error("Network error GET %s: %s", url, str(e))
        return {"error": "network_error", "text": str(e)}


# Tool functions (intend to be used by agent loop)
def navigate(url: str) -> Dict[str, Any]:
    return _post("/navigate", {"url": url})


def get_page_content() -> Dict[str, Any]:
    return _get("/get_page_content")


def click(selector: str) -> Dict[str, Any]:
    return _post("/click", {"selector": selector})


def fill(selector: str, value: str) -> Dict[str, Any]:
    return _post("/fill", {"selector": selector, "value": value})


def press(selector: Optional[str], key: str) -> Dict[str, Any]:
    payload = {"key": key}
    if selector:
        payload["selector"] = selector
    return _post("/press", payload)
