import asyncio
import re
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
from utils.logger import get_logger
from utils.config import MCP_HOST, MCP_PORT
from datetime import datetime
logger = get_logger("mcp_server")

app = FastAPI()
# Globals for playwright
_play = None
_browser = None
_page = None
_lock = asyncio.Lock()  # single page lock to serialize operations


class NavigateReq(BaseModel):
    url: str


class ClickReq(BaseModel):
    selector: str


class FillReq(BaseModel):
    selector: str
    value: str


class PressReq(BaseModel):
    selector: Optional[str] = None
    key: str


@app.on_event("startup")
async def startup_playwright():
    """
    Start Playwright and a persistent browser+page on server startup.
    """
    global _play, _browser, _page
    from playwright.async_api import async_playwright

    logger.info("Starting Playwright...")
    _play = await async_playwright().start()
    # headless browser (set True for headless)
    _browser = await _play.chromium.launch(headless=False)
    context = await _browser.new_context()
    _page = await context.new_page()
    logger.info("Playwright started and page created.")


@app.on_event("shutdown")
async def shutdown_playwright():
    global _play, _browser
    logger.info("Shutting down Playwright...")
    try:
        if _browser:
            await _browser.close()
        if _play:
            await _play.stop()
    except Exception as e:
        logger.exception("Error shutting down playwright: %s", e)


@app.post("/navigate")
async def navigate(req: NavigateReq):
    global _page
    async with _lock:
        try:
            logger.info("Navigating to %s", req.url)
            response = await _page.goto(req.url, wait_until="load", timeout=30000)
            status = response.status if response else None
            current_url = _page.url
            logger.info("Navigation finished: status=%s url=%s", status, current_url)
            return {"success": True, "status": status, "url": current_url, "log": f"navigated to {current_url}"}
        except Exception as e:
            logger.exception("navigate failed")
            raise HTTPException(status_code=500, detail=str(e))


@app.get("/get_page_content")
async def get_page_content():
    global _page
    async with _lock:
        try:
            html = await _page.content()
            url = _page.url
            logger.info("Fetched page content (len=%d) for %s", len(html), url)
            return {"success": True, "url": url, "html": html}
        except Exception as e:
            logger.exception("get_page_content failed")
            raise HTTPException(status_code=500, detail=str(e))


async def _click_with_fallback(selector: str):
    """
    Robust click helper with multiple fallbacks and JS-based search.
    Returns a descriptive log string on success or raises a helpful exception.
    """
    global _page
    last_err = None

    async def try_locator_click(loc: str, wait_for_visible: bool = True, wait_timeout: int = 15000):
        """
        Wait for locator to be visible (optionally) then click the first match.
        """
        if wait_for_visible:
            await _page.locator(loc).first.wait_for(state="visible", timeout=wait_timeout)
        await _page.locator(loc).first.click(timeout=5000)
        return f"clicked {loc}"

    # 1) Try direct click (fast, often works if selector is valid Playwright locator)
    try:
        return await try_locator_click(selector, wait_for_visible=False)
    except Exception as e:
        last_err = e
        logger.debug("Primary click failed: %s", e)

    # 2) Normalize :has-text('...') single quotes -> double quotes and retry
    try:
        normalized = re.sub(r":has-text\(\s*'([^']*)'\s*\)", r':has-text("\1")', selector)
        if normalized != selector:
            logger.info("Fallback: normalized has-text single->double quotes: %s", normalized)
            try:
                return await try_locator_click(normalized)
            except Exception as e:
                last_err = e
                logger.debug("Normalized locator failed: %s", e)
    except Exception as e:
        last_err = e
        logger.debug("Normalization step error: %s", e)

    # 3) Extract quoted text (if any) and try several tolerant locators
    try:
        m = re.search(r':has-text\(\s*"(.*?)"\s*\)', selector)
        text_token = None
        if m:
            text_token = m.group(1).strip()
        else:
            m2 = re.search(r"['\"]([^'\"]{1,200})['\"]", selector)
            if m2:
                text_token = m2.group(1).strip()

        if text_token:
            # 3a) If selector has a leading tag name, try tag:has-text(...) first
            tag_match = re.match(r"^\s*([a-zA-Z0-9_\-]+)", selector)
            if tag_match:
                tag = tag_match.group(1)
                loc_tag = f'{tag}:has-text("{text_token}")'
                logger.info("Fallback: trying tag-based has-text locator: %s", loc_tag)
                try:
                    return await try_locator_click(loc_tag)
                except Exception as e:
                    last_err = e
                    logger.debug("Tag-based has-text failed: %s", e)

            # 3b) Try any-element :has-text(...)
            loc_any = f':has-text("{text_token}")'
            logger.info("Fallback: trying any-element has-text locator: %s", loc_any)
            try:
                return await try_locator_click(loc_any)
            except Exception as e:
                last_err = e
                logger.debug("Any-element has-text failed: %s", e)

            # 3c) Try Playwright text selector
            loc_text = f'text="{text_token}"'
            logger.info("Fallback: trying text selector: %s", loc_text)
            try:
                return await try_locator_click(loc_text)
            except Exception as e:
                last_err = e
                logger.debug("text selector failed: %s", e)
    except Exception as e:
        last_err = e
        logger.debug("Text token extraction failed: %s", e)

    # 4) JS fallback: case-insensitive substring search across document, scroll into view and click
    try:
        # JS will:
        #  - find the first visible element whose innerText (trimmed) includes the target substring (case-insensitive)
        #  - scroll it into view and click it
        js_click_by_text = """
        (target) => {
            if (!target) return false;
            const findVisible = (root) => {
                const walker = document.createTreeWalker(root || document, NodeFilter.SHOW_ELEMENT, null, false);
                let node;
                while (node = walker.nextNode()) {
                    try {
                        const style = window.getComputedStyle(node);
                        if (style && (style.display === 'none' || style.visibility === 'hidden' || parseFloat(style.opacity||1) === 0)) {
                            continue;
                        }
                        const txt = (node.innerText || '').trim();
                        if (!txt) continue;
                        if (txt.toLowerCase().includes(target.toLowerCase())) {
                            // ensure element is visible in viewport after scroll
                            node.scrollIntoView({block: 'center', inline: 'center', behavior: 'auto'});
                            node.click();
                            return true;
                        }
                    } catch (e) {
                        // ignore nodes that throw
                    }
                }
                return false;
            };
            // try main document
            if (findVisible(document)) return true;
            // try shadow roots
            const all = Array.from(document.querySelectorAll("*"));
            for (const el of all) {
                try {
                    if (el.shadowRoot) {
                        if (findVisible(el.shadowRoot)) return true;
                    }
                } catch (_) {}
            }
            // try iframes (same-origin only)
            const iframes = Array.from(document.querySelectorAll('iframe'));
            for (const f of iframes) {
                try {
                    const doc = f.contentDocument;
                    if (doc && findVisible(doc)) return true;
                } catch (_) {}
            }
            return false;
        }
        """
        # use the best text_token if present, otherwise try a plain token from selector
        js_target = None
        if 'text_token' in locals() and text_token:
            js_target = text_token
        else:
            plain = re.sub(r'[^a-zA-Z0-9\s]', ' ', selector).strip()
            if plain:
                js_target = plain.split()[0]

        if js_target:
            logger.info("Fallback: attempting JS click for token: %s", js_target)
            clicked = await _page.evaluate(js_click_by_text, js_target)
            if clicked:
                return f"clicked (js fallback) element containing text '{js_target}'"
            else:
                last_err = Exception("JS fallback did not find/click element")
    except Exception as e:
        last_err = e
        logger.debug("JS fallback failed: %s", e)

    # 5) Save debugging artifacts: screenshot + page HTML
    try:
        ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        screenshot_path = f"/tmp/mcp_click_failure_{ts}.png"
        html_path = f"/tmp/mcp_click_failure_{ts}.html"
        try:
            await _page.screenshot(path=screenshot_path, full_page=True)
            logger.info("Saved screenshot to %s", screenshot_path)
        except Exception as e:
            logger.debug("Failed to save screenshot: %s", e)
        try:
            html = await _page.content()
            with open(html_path, "w", encoding="utf-8") as fh:
                fh.write(html)
            logger.info("Saved page HTML to %s", html_path)
        except Exception as e:
            logger.debug("Failed to save page HTML: %s", e)
    except Exception:
        pass

    logger.exception("All click attempts failed for selector: %s", selector)
    raise last_err or Exception(f"Could not click selector: {selector}")


@app.post("/click")
async def click(req: ClickReq):
    global _page
    async with _lock:
        try:
            logger.info("Clicking selector: %s", req.selector)
            log = await _click_with_fallback(req.selector)
            return {"success": True, "log": log}
        except Exception as e:
            logger.exception("click failed")
            raise HTTPException(status_code=500, detail=str(e))


@app.post("/fill")
async def fill(req: FillReq):
    global _page
    async with _lock:
        try:
            logger.info("Filling selector: %s with value: <redacted-length-%d>", req.selector, len(req.value))
            try:
                await _page.fill(req.selector, req.value, timeout=10000)
                return {"success": True, "log": f"filled {req.selector}"}
            except Exception as e:
                # If the fill fails due to invalid selector, attempt fallback: find input by placeholder or name
                msg = str(e)
                logger.debug("Primary fill attempt failed: %s", msg)
                if "not a valid selector" in msg or "querySelectorAll" in msg:
                    # try placeholder match
                    m = re.search(r'placeholder\s*=\s*["\']([^"\']+)["\']', req.selector)
                    if m:
                        ph = m.group(1)
                        locator = f'input[placeholder="{ph}"]'
                        logger.info("Fallback fill using placeholder locator: %s", locator)
                        await _page.fill(locator, req.value, timeout=10000)
                        return {"success": True, "log": f"filled (fallback) {locator}"}
                    # try input[type="..."] patterns or name attribute
                    m2 = re.search(r'name\s*=\s*["\']([^"\']+)["\']', req.selector)
                    if m2:
                        name = m2.group(1)
                        locator = f'input[name="{name}"]'
                        logger.info("Fallback fill using name locator: %s", locator)
                        await _page.fill(locator, req.value, timeout=10000)
                        return {"success": True, "log": f"filled (fallback) {locator}"}
                # otherwise re-raise
                raise
        except Exception as e:
            logger.exception("fill failed")
            raise HTTPException(status_code=500, detail=str(e))


@app.post("/press")
async def press(req: PressReq):
    global _page
    async with _lock:
        try:
            if req.selector:
                logger.info("Pressing key '%s' on selector %s", req.key, req.selector)
                try:
                    await _page.press(req.selector, req.key, timeout=10000)
                except Exception as e:
                    msg = str(e)
                    logger.debug("Primary press attempt failed: %s", msg)
                    # fallback: try locator by text or direct keyboard press if selector invalid
                    if "not a valid selector" in msg or "querySelectorAll" in msg:
                        m = re.search(r"['\"]([^'\"]{1,200})['\"]", req.selector)
                        if m:
                            txt = m.group(1)
                            locator = f'text="{txt}"'
                            logger.info("Fallback press using locator: %s", locator)
                            await _page.locator(locator).first.press(req.key, timeout=10000)
                        else:
                            # as a last resort, press key on page
                            logger.info("Fallback press: pressing key on page because selector invalid.")
                            await _page.keyboard.press(req.key)
                    else:
                        raise
            else:
                logger.info("Pressing key '%s' on page", req.key)
                await _page.keyboard.press(req.key)
            return {"success": True, "log": f"pressed {req.key} (selector={req.selector})"}
        except Exception as e:
            logger.exception("press failed")
            raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    logger.info("Starting MCP server (uvicorn)...")
    uvicorn.run("mcp_server.server:app", host=MCP_HOST, port=MCP_PORT, log_level="info", reload=False)
