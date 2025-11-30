import json
from typing import Optional, Dict, Any, List
from utils.config import GEMINI_API_KEY, GEMINI_MODEL
from utils.logger import get_logger

logger = get_logger("gemini_controller")

try:
    from google import genai
except Exception as e:
    raise RuntimeError("Missing google-genai package. Install 'google-genai' in your environment.") from e


class GeminiController:
    def __init__(self, api_key: Optional[str] = None, model: str = None):
        if api_key is None:
            api_key = GEMINI_API_KEY
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY environment variable must be set (Gemini Developer API key).")
        self.model = model or GEMINI_MODEL or "gemini-2.0-flash"
        self.client = genai.Client(api_key=api_key)
        logger.info("GeminiController initialized with model=%s", self.model)

    def _build_prompt(self, html: str, goal: str, history: List[Dict[str, str]] = None) -> str:
        """
        Build an instruction prompt that asks Gemini to output a single JSON describing the next action.
        We include only a short HTML snippet + goal + recent history to keep prompt short.

        NOTE: This prompt now includes explicit instructions for retrying after failures.
        The agent will provide feedback in history entries like:
        error: Element not visible / Element not editable / HTTP 500 / iframe / etc.
        When you see such an entry, choose an alternative strategy (different selector, scrolling, focus/click then fill,
        use button text selectors, try navigate, or press Enter) and return a single JSON action as before.
        """
        hist_txt = ""
        if history:
            hist_txt = "\n".join([f"{h['actor']}: {h['text']}" for h in history[-12:]])
        # We trim HTML length to avoid token explosion; include the top-of-page context: title and first 50KB
        html_snippet = html[:50000]  # keep first 50k chars

        prompt = f"""
    You are a web navigation agent. The user's goal is: {goal}

    You are given the current page HTML (first ~50KB) and the recent step history (most recent last):
    {hist_txt}

    HTML: {html_snippet}

    Your job: choose exactly one action to perform next and reply with ONLY valid JSON (no extra text) with these fields:
    - action: one of "navigate", "click", "fill", "press", "done"
    - selector: OPTIONAL. If action requires a selector, provide a CSS selector or XPath (Make it the smallest you can).
    - value: OPTIONAL. For "fill" provide the text value to enter.
    - key: OPTIONAL. For "press" provide the key (e.g., "Enter", "Tab").
    - reason: OPTIONAL short explanation (one sentence).

    ==============================
    IMPORTANT - WHEN YOU SEE A FAILURE IN HISTORY
    ==============================
    If the last agent action failed, there will be a history entry from actor "error" describing the failure (e.g. "action_error click: Element not visible", "http_error 500 from /fill", "no node found for selector", "inside iframe", etc.).

    When you detect such an error, try ONE of the following alternative strategies (prefer in this order):
    1. Use a more stable selector (prefer attributes: name, type, placeholder, aria-label, autocomplete).
    Examples: input[name=email], input[type=password], input[placeholder="Email"]
    2. Try focusing the element first: return a click on the input or the parent element, then next loop will fill.
    3. Try scrolling into view / wait for it (you can request a click/press or navigate instead).
    4. If the element is inside an iframe, prefer "navigate" to the iframe src or indicate "done" with reason if unreachable.
    5. If filling fails repeatedly, try pressing Enter on the password field or submitting the form via button:has-text("Submit").

    Always prefer short, stable selectors. **Do not return dynamic IDs or long Tailwind class lists.**
    Escape Playwright-special characters when necessary (e.g. ":" -> "\\:", "/" -> "\\/") if you must use them.

    If you cannot find a safe selector but can describe the element, choose a text-based selector or a "navigate" action to a URL that will reveal the element.

    ==============================
    Examples of valid output:
    {{"action":"click","selector":"button:has-text('Login')"}}
    {{"action":"fill","selector":"input[name=email]","value":"demo@test.com"}}
    {{"action":"press","selector":"input[name=password]","key":"Enter"}}
    {{"action":"navigate","value":"https://example.com/next-page"}}
    {{"action":"done","reason":"Logged in"}}

    Return only one JSON object and nothing else.
    """
        return prompt

    def generate_action(
        self, 
        html: str, 
        goal: str, 
        history: Optional[List[Dict[str, str]]] = None, 
        retries: int = 2
    ) -> Dict[str, Any]:
        """
        Ask Gemini for the next action. Returns parsed JSON dict.
        Cleans response, handles markdown backticks, and retries if JSON parsing fails.
        """
        prompt = self._build_prompt(html, goal, history or [])

        for attempt in range(1, retries + 2):  # first attempt + retries
            logger.info("Sending prompt to Gemini (model=%s), attempt %d...", self.model, attempt)
            response = self.client.models.generate_content(model=self.model, contents=prompt)
            text = getattr(response, "text", None) or str(response)
            text = text.strip()
            logger.info("Gemini raw response length=%d", len(text))

            # Clean Gemini response: remove triple backticks and leading 'json'
            clean = text
            if clean.startswith("```"):
                clean = clean.strip("`").strip()
                if clean.lower().startswith("json"):
                    clean = clean[4:].strip()
            clean = clean.replace("```", "").strip()

            # Attempt to parse JSON from anywhere in the string
            json_obj = None
            for start in range(len(clean)):
                if clean[start] == "{":
                    try:
                        candidate = clean[start:]
                        json_obj = json.loads(candidate)
                        break
                    except Exception:
                        continue

            # Fallback: try parsing the whole cleaned string
            if json_obj is None:
                try:
                    json_obj = json.loads(clean)
                except Exception as e:
                    logger.warning("Attempt %d: Failed to parse JSON. Cleaned text: %s", attempt, clean[:200])
                    if attempt == retries + 1:
                        logger.error("Gemini did not return parseable JSON after %d attempts. Raw: %s", retries, text[:500])
                        raise RuntimeError(f"Gemini did not return parseable JSON after {retries} retries. Raw: {text[:1000]}") from e
                    continue  # retry

            logger.info("Parsed action: %s", json.dumps(json_obj))
            return json_obj
