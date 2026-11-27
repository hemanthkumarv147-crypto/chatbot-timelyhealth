"""Loopback-only staging rehearsal. Requires the copied index and local Ollama."""
import concurrent.futures
import http.client
import json
import os
import re
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import psutil
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.browser import use_project_browsers


class Proxy(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        self.do_GET()

    def do_OPTIONS(self):
        self.do_GET()

    def do_GET(self):
        if self.headers.get("Host") != self.server.authority:
            self.send_error(421)
            return
        if self.server.redirect:
            self.send_response(308)
            self.send_header("Location", self.server.origin + self.path)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.path == "/embed" and self.command == "GET":
            html = (ROOT / "staging/embed.html").read_text(encoding="utf-8")
            api = self.server.api_origin
            content = html.replace('src="/static/', f'src="{api}/static/').replace(
                'data-api-base=""', f'data-api-base="{api}"',
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
            return
        if self.path not in {"/chat", "/ready", "/reset"} and not self.path.startswith("/static/"):
            self.send_error(404)
            return
        size = int(self.headers.get("Content-Length", "0"))
        if size > 2048:
            self.send_error(413)
            return
        headers = {
            key: self.headers[key]
            for key in ("Content-Type", "Accept", "Origin", "Access-Control-Request-Method",
                        "Access-Control-Request-Headers") if key in self.headers
        }
        headers.update({"Host": self.server.authority, "X-Forwarded-For": self.client_address[0],
                        "X-Forwarded-Proto": "https", "Accept-Encoding": "identity"})
        upstream = http.client.HTTPConnection("127.0.0.1", self.server.upstream, timeout=30)
        try:
            upstream.request(self.command, self.path, self.rfile.read(size) if size else None, headers)
            response = upstream.getresponse()
            self.send_response(response.status)
            skipped = {"connection", "transfer-encoding", "server", "date"}
            for key, value in response.getheaders():
                if key.lower() not in skipped:
                    self.send_header(key, value)
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            while chunk := response.read1(8192):
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionRefusedError, ssl.SSLEOFError):
            pass
        finally:
            upstream.close()

    def log_message(self, *_args):
        pass


def start_proxy(upstream, origin=None, tls=None, api_origin=""):
    server = ThreadingHTTPServer(("127.0.0.1", 0), Proxy)
    server.authority = f"localhost:{server.server_port}"
    server.origin = origin
    server.api_origin = api_origin
    server.redirect = origin is not None
    server.upstream = upstream
    if tls:
        server.socket = tls.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def browser_check(origin):
    use_project_browsers()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(ignore_https_errors=True)
        page.goto(origin + "/embed")
        page.get_by_role("button", name="Open Timely Health AI").click()
        dialog = page.get_by_role("dialog")
        assert dialog.is_visible()
        assert dialog.locator(".th-chat-grid button").count() == 6
        queries = (
            "List all products", "Tell me about the second item", "Services",
            "What membership options does Timely Health offer?", "How can I contact Timely Health?",
            "Can you outline your privacy practices?", "What can families get from Timely Health?",
            "Which products can export invoices?",
        )
        for question in queries:
            answers = page.locator(".th-chat-row").count()
            page.get_by_role("textbox").fill(question)
            started = time.perf_counter()
            with page.expect_response(lambda response: response.url.endswith("/chat"), timeout=25000) as pending:
                page.get_by_role("textbox").press("Enter")
            assert pending.value.status == 200
            page.wait_for_function(
                """count => document.querySelectorAll('.th-chat-row').length >= count + 2 &&
                   !document.querySelector('.th-chat-thinking')""", arg=answers, timeout=25000,
            )
            page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
            bubble = page.locator(".th-chat-bubble").last.inner_text()
            source_count = page.locator(".th-chat-row").last.locator("a[href^='https:']").count()
            print("BROWSER", question, round(time.perf_counter()-started, 3),
                  json.dumps(bubble[:140]), source_count, flush=True)
        page.keyboard.press("Escape")
        assert dialog.is_hidden()
        page.set_viewport_size({"width": 390, "height": 844})
        page.get_by_role("button", name="Open Timely Health AI").click()
        assert dialog.is_visible()
        assert dialog.bounding_box()["width"] <= 390
        browser.close()


def run_load(client_settings, upstream_pid, ollama_url, duration, log_path):
    questions = ("List all products", "Tell me about the second item", "Services",
                 "How does the hiring platform organize candidates?", "Which products can export invoices?",
                 "Compare the privacy approaches described for Timely Health and Iryax.")
    levels = (1, 5, 10, 20) if os.environ.get("STAGING_LOAD_20") == "1" else (1, 5, 10)
    for users in levels:
        log_offset = log_path.stat().st_size
        began = time.perf_counter()
        deadline = began + duration

        def worker(index):
            rows = []
            session = None
            with httpx.Client(**client_settings) as client:
                while time.perf_counter() < deadline:
                    question = questions[(len(rows) + index * 2) % len(questions)]
                    started = time.perf_counter()
                    first = None
                    mode = "incomplete"
                    try:
                        with client.stream("POST", "/chat", json={"question": question, "session_id": session},
                                           headers={"Accept": "text/event-stream; progress=1"}) as response:
                            status = response.status_code
                            if status == 200:
                                for line in response.iter_lines():
                                    if not line.startswith("data: "):
                                        continue
                                    event = json.loads(line[6:])
                                    session = event.get("session_id", session)
                                    if first is None and event.get("type") == "token" and event.get("text"):
                                        first = time.perf_counter()-started
                                    if event.get("type") in {"done", "error"}:
                                        mode = event["type"]
                            else:
                                mode = "rejected"
                    except httpx.TimeoutException:
                        status, mode = 0, "timeout"
                    except (httpx.HTTPError, ValueError):
                        status, mode = 0, "error"
                    rows.append((status, mode, first, time.perf_counter()-started))
                    time.sleep(2 if status in {429, 503} else 0.5)
            return rows

        samples = []
        app = psutil.Process(upstream_pid)
        app.cpu_percent()
        psutil.cpu_percent()
        with concurrent.futures.ThreadPoolExecutor(max_workers=users) as pool:
            futures = [pool.submit(worker, index) for index in range(users)]
            while not all(future.done() for future in futures):
                rss = sum(process.memory_info().rss for process in [app, *app.children(recursive=True)])
                samples.append((rss, psutil.virtual_memory().used, psutil.cpu_percent()))
                time.sleep(0.5)
            rows = [row for future in futures for row in future.result()]

        def percentile(values, fraction):
            values = sorted(values)
            return round(values[max(0, int(len(values)*fraction+0.999)-1)], 3) if values else None

        ok = [row for row in rows if row[1] == "done"]
        counts = {str(status): sum(row[0] == status for row in rows) for status in (200, 429, 503)}
        models = httpx.get(ollama_url + "/api/ps", timeout=3).json()["models"]
        with log_path.open("rb") as log:
            log.seek(log_offset)
            stage_log = log.read().decode("utf-8", errors="replace")
        def stage_values(pattern):
            return [float(value) for value in re.findall(pattern, stage_log)]

        generation = stage_values(r"\[LATENCY\] Generation: ([\d.]+)s")
        retrieval = stage_values(r"\[LATENCY\] Retrieval: ([\d.]+)s")
        model_total = stage_values(r"\[OLLAMA TIMING\].*? total_s=([\d.]+)")
        first_model = stage_values(r"\[OLLAMA TIMING\].*? first_content_s=([\d.]+)")
        loop_lag = stage_values(r"chat_event_loop peak_lag_ms=([\d.]+)")
        active = stage_values(r"\bactive(?:_at_admission)?=(\d+)")
        retries = len(re.findall(r"\[LATENCY\] Quality retry:", stage_log))

        print("LOAD", json.dumps(dict(users=users, requests=len(rows), statuses=counts,
              rps=round(len(rows)/(time.perf_counter()-began), 2),
              completed=len(ok), active_peak=max(active, default=None), waiting_for_admission=0,
              generation_calls=len(generation), quality_retries=retries,
              generation_p50=percentile(generation, .5), generation_p95=percentile(generation, .95),
              retrieval_p50=percentile(retrieval, .5), retrieval_p95=percentile(retrieval, .95),
              model_http_p95=percentile(model_total, .95), model_first_content_p95=percentile(first_model, .95),
              peak_loop_lag_ms=max(loop_lag, default=None),
              errors=sum(row[1] not in {"done", "rejected"} for row in rows),
              timeouts=sum(row[1] == "timeout" for row in rows),
              p50_first=percentile([row[2] for row in ok if row[2] is not None], .5),
              p95_first=percentile([row[2] for row in ok if row[2] is not None], .95),
              p50_total=percentile([row[3] for row in ok], .5), p95_total=percentile([row[3] for row in ok], .95),
              peak_app_mib=round(max(row[0] for row in samples)/1048576), peak_host_mib=round(max(row[1] for row in samples)/1048576),
              peak_cpu_percent=max(row[2] for row in samples),
              model_mib={model["name"]:round(model["size"]/1048576) for model in models},
              model_vram_mib={model["name"]:round(model.get("size_vram", 0)/1048576) for model in models})), flush=True)


def main():
    selected = Path(os.environ["CHROMA_DB_PATH"]).resolve(strict=True)
    if selected.is_relative_to(ROOT / "data"):
        raise ValueError("Use an isolated Chroma copy outside project data")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        upstream = sock.getsockname()[1]
    openssl = os.environ.get("STAGING_OPENSSL", "openssl")
    with tempfile.TemporaryDirectory(prefix="th-staging-") as directory:
        cert, key = (str(Path(directory) / name) for name in ("cert.pem", "key.pem"))
        subprocess.run([openssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
                        "-subj", "/CN=localhost", "-addext", "subjectAltName=DNS:localhost",
                        "-keyout", key, "-out", cert], check=True, capture_output=True)
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.minimum_version = ssl.TLSVersion.TLSv1_2
        tls.load_cert_chain(cert, key)
        proxy = start_proxy(upstream, tls=tls)
        origin = "https://" + proxy.authority
        web = start_proxy(upstream, tls=tls, api_origin=origin)
        web_origin = "https://" + web.authority
        redirect = start_proxy(upstream, origin=web_origin)
        env = {**os.environ, "APP_ENV": "production", "PYTHONUNBUFFERED": "1", "WEBSITE_SYNC_ENABLED": "0",
               "WEBSITE_DEEP_SYNC_ENABLED": "0", "ADMIN_SYNC_TOKEN": "", "CORS_ORIGINS": web_origin,
               "FORWARDED_ALLOW_IPS": "127.0.0.1", "RATE_LIMIT_PER_MINUTE": os.environ.get("STAGING_RATE_LIMIT", "120"), "RAG_DEBUG": "0"}
        log_path = Path(os.environ.get("STAGING_LOG", str(Path(directory) / "api.log")))
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.api.main:app", "--host",
                                        "127.0.0.1", "--port", str(upstream), "--no-access-log"], cwd=ROOT,
                                       env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                client_settings = dict(base_url=origin, verify=ssl.create_default_context(cafile=cert), timeout=25, trust_env=False)
                with httpx.Client(**client_settings) as client:
                    for _ in range(100):
                        try:
                            if client.get("/ready").status_code == 200:
                                break
                        except httpx.TransportError:
                            pass
                        time.sleep(0.25)
                    else:
                        raise RuntimeError("Readiness timed out")
                    assert httpx.get("http://" + redirect.authority + "/embed", trust_env=False).headers["location"] == web_origin + "/embed"
                    assert client.get("/ready", headers={"Host": "wrong.example"}).status_code == 421
                    assert client.post("/api/sync").status_code == 404
                    assert client.post("/chat", content=b"x"*2049).status_code == 413
                    assert client.options("/chat", headers={"Origin": "https://other.example",
                        "Access-Control-Request-Method": "POST"}).status_code == 400
                    with client.stream("POST", "/chat", json={"question": "Hello"},
                                       headers={"Accept": "text/event-stream; progress=1"}) as response:
                        assert response.headers.get("Content-Encoding") is None
                        events = [json.loads(line[6:])["type"] for line in response.iter_lines() if line.startswith("data: ")]
                        assert events[0] == "meta" and events[-1] == "done" and "token" in events
                    if os.environ.get("STAGING_CHECK_TIMING") == "1":
                        started = time.perf_counter()
                        times = {}
                        with client.stream("POST", "/chat", json={"question": "Which products can export invoices?"},
                                           headers={"Accept": "text/event-stream; progress=1"}) as response:
                            for line in response.iter_lines():
                                if line.startswith("data: "):
                                    kind = json.loads(line[6:])["type"]
                                    times.setdefault(kind, round(time.perf_counter() - started, 3))
                        assert times["meta"] < times["token"] <= times["done"]
                        print("SSE_TIMING", times, flush=True)

                    if os.environ.get("STAGING_CHECK_RATE") == "1":
                        sessions = []
                        statuses = []
                        for index in range(1, 5):
                            response = client.post("/chat", json={"question": "Hello", "session_id": "caller-selected"},
                                                   headers={"Accept": "application/json",
                                                            "X-Forwarded-For": f"192.0.2.{index}"})
                            statuses.append(response.status_code)
                            if response.status_code == 200:
                                sessions.append(response.json()["session_id"])
                            elif response.status_code == 429:
                                assert response.headers.get("Retry-After")
                        assert len(sessions) >= 2 and len(set(sessions)) == len(sessions)
                        assert "caller-selected" not in sessions and statuses[-1] == 429
                        print("RATE_AND_SESSION", statuses, flush=True)

                    print("PROXY tls_verified redirect host admin body cors sse", events, flush=True)
                if os.environ.get("STAGING_BROWSER", "1") == "1":
                    browser_check(web_origin)
                duration = int(os.environ.get("STAGING_LOAD_SECONDS", "20"))
                if duration > 0:
                    run_load(client_settings, process.pid, env.get("OLLAMA_HOST", "http://127.0.0.1:11434"), duration, log_path)
            finally:
                process.terminate()
                process.wait(timeout=10)
                proxy.shutdown()
                redirect.shutdown()
                web.shutdown()


if __name__ == "__main__":
    main()
