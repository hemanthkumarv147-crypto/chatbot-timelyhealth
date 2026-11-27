"""Render JavaScript pages with a project-local Playwright Chromium."""
from __future__ import annotations

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

from config import settings


BROWSERS_DIR = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "timelyhealth-playwright"
if os.name != "nt":
    BROWSERS_DIR = Path.home() / ".cache" / "timelyhealth-playwright"


def use_project_browsers() -> Path:
    BROWSERS_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(BROWSERS_DIR)
    return BROWSERS_DIR


def _new_playwright_loop():
    if os.name == "nt":
        return asyncio.ProactorEventLoop()
    return asyncio.new_event_loop()


async def _render_page_async(url, user_agent, timeout_ms, async_playwright):
    from playwright.async_api import TimeoutError as PlaywrightTimeoutError

    wants_prices = any(
        part in (url or "").lower() for part in ("membership", "pricing", "plan")
    )
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=True)
        try:
            page = await browser.new_page(user_agent=user_agent, service_workers="block")
            allowed_hosts = {
                host.lower().removeprefix("www.") for host in settings.website_allowed_hosts
            }

            async def allowed_route(route):
                target = urlparse(route.request.url)
                host = (target.hostname or "").lower().removeprefix("www.")
                if (target.scheme not in {"http", "https"} or host not in allowed_hosts
                        or target.username is not None or target.password is not None):
                    await route.abort()
                    return
                response = await route.fetch(max_redirects=0, timeout=timeout_ms)
                try:
                    if 300 <= response.status < 400:
                        await route.abort()
                    else:
                        await route.fulfill(response=response)
                finally:
                    await response.dispose()

            await page.route("**/*", allowed_route)
            await page.goto(
                url,
                wait_until="domcontentloaded",
                timeout=timeout_ms,
            )
            try:
                await page.wait_for_function(
                    "document.body && (document.body.innerText || '').trim().length > 80",
                    timeout=15000,
                )
            except PlaywrightTimeoutError:
                try:
                    await page.wait_for_load_state("networkidle", timeout=8000)
                except PlaywrightTimeoutError:
                    await page.wait_for_timeout(1500)

            await page.evaluate(
                "window.scrollTo(0, Math.max(document.body.scrollHeight, 800))"
            )
            price_timeout = 12000 if wants_prices else 2500
            try:
                await page.wait_for_function(
                    r"() => /₹\s*\d|Rs\.?\s*\d|\d+\s*\/mo/i.test(document.body.innerText || '')",
                    timeout=price_timeout,
                )
            except PlaywrightTimeoutError:
                await page.wait_for_timeout(3500 if wants_prices else 800)

            await page.evaluate(
                """() => {
                    for (const element of document.querySelectorAll(
                        'body [hidden], body [aria-hidden="true"]'
                    )) {
                        element.remove();
                    }
                    for (const element of [...document.querySelectorAll('body *')].reverse()) {
                        if (!element.isConnected) continue;
                        const style = window.getComputedStyle(element);
                        if (style.display === 'none' || style.visibility === 'hidden') {
                            element.remove();
                        }
                    }
                }"""
            )
            return await page.content()
        finally:
            await browser.close()


def _render_page_in_worker(url, user_agent, timeout_ms, async_playwright):
    loop = _new_playwright_loop()
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(
            _render_page_async(url, user_agent, timeout_ms, async_playwright)
        )
    finally:
        try:
            loop.run_until_complete(loop.shutdown_asyncgens())
        finally:
            loop.close()
            asyncio.set_event_loop(None)


def render_page_html(url: str, user_agent: str, timeout_ms: int = 45000) -> str:
    """Return rendered HTML using a subprocess-capable, isolated event loop."""
    use_project_browsers()
    try:
        from playwright.async_api import async_playwright
    except ImportError as exc:
        raise RuntimeError(
            "Playwright is required to render JavaScript-only pages."
        ) from exc

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="website-playwright") as pool:
        return pool.submit(
            _render_page_in_worker,
            url,
            user_agent,
            timeout_ms,
            async_playwright,
        ).result()
