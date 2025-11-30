import argparse
import threading
import time
import requests
import uvicorn

from utils.logger import get_logger
from langchain_agent.agent import NavigationAgent

logger = get_logger("run_task")


def start_mcp_server():
    config = uvicorn.Config(
        "mcp_server.server:app",
        host="127.0.0.1",
        port=8001,
        reload=False,
        log_level="info"
    )
    server = uvicorn.Server(config)
    server.run()


def wait_for_server_ready(url="http://127.0.0.1:8001/navigate", timeout=20):
    """Keep pinging the server until it's accepting POST requests."""
    start = time.time()
    while True:
        if time.time() - start > timeout:
            raise RuntimeError("MCP server did not start within timeout")

        try:
            r = requests.post(url, json={"url": "https://example.com"}, timeout=1)
            if r.status_code != 500:   # any valid response means server is alive
                logger.info("MCP server is now ready.")
                return
        except Exception:
            pass

        logger.info("Waiting for MCP server to start...")
        time.sleep(0.5)


def main():
    # Start MCP server thread
    server_thread = threading.Thread(target=start_mcp_server, daemon=True)
    server_thread.start()

    # Wait for server to respond
    wait_for_server_ready()

    # Parse args
    parser = argparse.ArgumentParser(description="Run the LangChain + Gemini navigation agent.")
    parser.add_argument("--url", required=True)
    parser.add_argument("--goal", required=True)
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    # Run agent
    agent = NavigationAgent(model=args.model)
    result = agent.run(start_url=args.url, goal=args.goal)
    logger.info("Run result: %s", result)


if __name__ == "__main__":
    main()
