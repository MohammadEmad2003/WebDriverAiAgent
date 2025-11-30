import time
from typing import List, Dict, Any
from utils.config import MAX_STEPS
from utils.logger import get_logger
from gemini_controller.controller import GeminiController
from langchain_agent import tools

logger = get_logger("agent")


class NavigationAgent:
    def __init__(self, gemini_api_key: str = None, model: str = None):
        self.gemini = GeminiController(api_key=gemini_api_key, model=model)
        self.history: List[Dict[str, Any]] = []

    def run(self, start_url: str, goal: str, max_steps: int = MAX_STEPS):
        logger.info("Starting agent run: start_url=%s goal=%s", start_url, goal)
        # initial navigation
        nav_r = tools.navigate(start_url)
        if nav_r.get("error"):
            logger.error("Initial navigate failed: %s", nav_r.get("text"))
            self.history.append({"actor": "error", "text": f"initial navigate failed: {nav_r.get('text')}"})
            # we could decide to continue or abort; here we abort early
            return {"status": "error", "error": "initial navigate failed", "details": nav_r.get("text"), "history": self.history}
        self.history.append({"actor": "agent", "text": f"navigate -> {start_url}"})

        steps = 0
        while steps < max_steps:
            steps += 1
            logger.info("=== STEP %d ===", steps)
            # 1) get page content
            page_resp = tools.get_page_content()
            if page_resp.get("error"):
                logger.error("get_page_content failed: %s", page_resp.get("text"))
                self.history.append({"actor": "error", "text": f"get_page_content failed: {page_resp.get('text')}"})
                # allow Gemini to propose a recovery action (like navigate somewhere else)
            html = page_resp.get("html", "")
            url = page_resp.get("url", "")
            self.history.append({"actor": "page", "text": f"url={url} html_len={len(html)}"})

            # 2) ask Gemini for next action
            try:
                action_obj = self.gemini.generate_action(html=html, goal=goal, history=self.history)
            except Exception as e:
                logger.exception("Gemini generation failed at step %d: %s", steps, e)
                # append error and let the loop continue so Gemini can be asked again next iteration
                self.history.append({"actor": "error", "text": f"gemini_generation_exception: {e}"})
                # small delay and continue
                time.sleep(0.5)
                continue

            # attempt the returned action, but allow retries with feedback
            attempt = 0
            max_action_attempts = 3
            while attempt < max_action_attempts:
                attempt += 1
                action = action_obj.get("action")
                if not action:
                    # malformed action — tell Gemini and retry
                    self.history.append({"actor": "error", "text": f"malformed_action: {action_obj}"})
                    logger.warning("Malformed action from Gemini: %s", action_obj)
                    try:
                        action_obj = self.gemini.generate_action(html=html, goal=goal, history=self.history)
                        continue
                    except Exception as e:
                        logger.exception("Gemini failed when asked to recover from malformed action: %s", e)
                        break

                # handle actions
                if action == "done":
                    reason = action_obj.get("reason", "")
                    logger.info("Agent signalled done: %s", reason)
                    self.history.append({"actor": "agent", "text": f"done: {reason}"})
                    return {"status": "done", "reason": reason, "steps": steps, "history": self.history}

                elif action == "navigate":
                    target = action_obj.get("value")
                    if not target:
                        self.history.append({"actor": "error", "text": "navigate without value"})
                        logger.error("navigate action without value -> asking model for alternative.")
                        try:
                            action_obj = self.gemini.generate_action(html=html, goal=goal, history=self.history)
                            continue
                        except Exception as e:
                            logger.exception("Gemini failed during retry for navigate: %s", e)
                            break
                    result = tools.navigate(target)
                    if result.get("error"):
                        err = result.get("text") or result.get("error")
                        logger.warning("navigate failed: %s", err)
                        self.history.append({"actor": "error", "text": f"action_error navigate: {err}"})
                        # ask model for new approach
                        try:
                            action_obj = self.gemini.generate_action(html=html, goal=goal, history=self.history)
                            continue
                        except Exception as e:
                            logger.exception("Gemini failed while retrying after navigate error: %s", e)
                            break
                    # success
                    self.history.append({"actor": "agent", "text": f"navigate -> {target}"})
                    logger.info("navigate result: %s", result.get("log"))
                    break  # action succeeded, exit retry loop

                elif action == "click":
                    selector = action_obj.get("selector")
                    if not selector:
                        logger.error("click action without selector -> asking model for alternative.")
                        self.history.append({"actor": "error", "text": "click without selector"})
                        try:
                            action_obj = self.gemini.generate_action(html=html, goal=goal, history=self.history)
                            continue
                        except Exception as e:
                            logger.exception("Gemini failed during retry for click: %s", e)
                            break
                    result = tools.click(selector)
                    if result.get("error"):
                        err = result.get("text") or result.get("error")
                        logger.warning("click failed: %s", err)
                        self.history.append({"actor": "error", "text": f"action_error click {selector}: {err}"})
                        try:
                            action_obj = self.gemini.generate_action(html=html, goal=goal, history=self.history)
                            continue
                        except Exception as e:
                            logger.exception("Gemini failed while retrying after click error: %s", e)
                            break
                    # success
                    self.history.append({"actor": "agent", "text": f"click -> {selector}"})
                    logger.info("click result: %s", result.get("log"))
                    break

                elif action == "fill":
                    selector = action_obj.get("selector")
                    value = action_obj.get("value", "")
                    if not selector:
                        logger.error("fill action without selector -> asking model for alternative.")
                        self.history.append({"actor": "error", "text": "fill without selector"})
                        try:
                            action_obj = self.gemini.generate_action(html=html, goal=goal, history=self.history)
                            continue
                        except Exception as e:
                            logger.exception("Gemini failed during retry for fill: %s", e)
                            break
                    result = tools.fill(selector, value)
                    if result.get("error"):
                        err = result.get("text") or result.get("error")
                        logger.warning("fill failed: %s", err)
                        self.history.append({"actor": "error", "text": f"action_error fill {selector}: {err}"})
                        # Preferred recovery strategies: ask model to try click-to-focus before fill, alternative selector, or press
                        try:
                            action_obj = self.gemini.generate_action(html=html, goal=goal, history=self.history)
                            continue
                        except Exception as e:
                            logger.exception("Gemini failed while retrying after fill error: %s", e)
                            break
                    # success
                    self.history.append({"actor": "agent", "text": f"fill {selector} -> <{len(value)} chars>"})
                    logger.info("fill result: %s", result.get("log"))
                    break

                elif action == "press":
                    selector = action_obj.get("selector")
                    key = action_obj.get("key")
                    if not key:
                        logger.error("press action without key -> asking model for alternative.")
                        self.history.append({"actor": "error", "text": "press without key"})
                        try:
                            action_obj = self.gemini.generate_action(html=html, goal=goal, history=self.history)
                            continue
                        except Exception as e:
                            logger.exception("Gemini failed during retry for press: %s", e)
                            break
                    result = tools.press(selector, key)
                    if result.get("error"):
                        err = result.get("text") or result.get("error")
                        logger.warning("press failed: %s", err)
                        self.history.append({"actor": "error", "text": f"action_error press {selector or 'page'}: {err}"})
                        try:
                            action_obj = self.gemini.generate_action(html=html, goal=goal, history=self.history)
                            continue
                        except Exception as e:
                            logger.exception("Gemini failed while retrying after press error: %s", e)
                            break
                    # success
                    self.history.append({"actor": "agent", "text": f"press {selector or 'page'} -> {key}"})
                    logger.info("press result: %s", result.get("log"))
                    break

                else:
                    logger.error("Unknown action from Gemini: %s", action)
                    self.history.append({"actor": "error", "text": f"unknown action {action}"})
                    try:
                        action_obj = self.gemini.generate_action(html=html, goal=goal, history=self.history)
                        continue
                    except Exception as e:
                        logger.exception("Gemini failed when asked to recover from unknown action: %s", e)
                        break

            else:
                # Executed when the while attempt loop exhausted without break (i.e., all attempts failed)
                logger.error("Action failed after %d attempts. Last action: %s", max_action_attempts, action_obj)
                return {"status": "error", "error": "action_failed_after_retries", "last_action": action_obj, "history": self.history}

            # small delay to avoid tight loop
            time.sleep(0.5)

        logger.warning("Max steps reached (%d).", max_steps)
        return {"status": "max_steps", "steps": steps, "history": self.history}
