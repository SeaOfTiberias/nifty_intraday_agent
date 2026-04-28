"""
Fyers OAuth2 authentication.

Flow
----
1. Build the Fyers auth-code URL.
2. Open it in the user's browser.
3. A tiny local HTTP server on FYERS_REDIRECT_URI captures the ?code= param.
4. Exchange the auth code for an access token.
5. Cache the token keyed to today's date so subsequent runs reuse it.

The cached token lives in FYERS_TOKEN_FILE (plain text, format: YYYYMMDD|TOKEN).
Delete that file or let a new day start to force re-authentication.
"""

import os
import time
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

from fyers_apiv3 import fyersModel

from config import FYERS_APP_ID, FYERS_SECRET, FYERS_REDIRECT_URI, FYERS_TOKEN_FILE


# ---------------------------------------------------------------------------
# Local redirect-capture server
# ---------------------------------------------------------------------------

class _CaptureHandler(BaseHTTPRequestHandler):
    """Single-request handler that plucks ?code= from the redirect URL."""

    captured_code: str | None = None

    def do_GET(self) -> None:
        params = parse_qs(urlparse(self.path).query)
        if "code" in params:
            _CaptureHandler.captured_code = params["code"][0]
            body = b"<h2>Authentication successful. You may close this tab.</h2>"
        else:
            body = b"<h2>No code found in redirect. Please retry.</h2>"
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(body)
        # Signal the server loop to stop
        threading.Thread(target=self.server.shutdown).start()

    def log_message(self, *_):  # suppress noisy HTTP logs
        pass


def _capture_auth_code(redirect_uri: str, timeout: int = 120) -> str | None:
    """
    Spin up a local HTTP server, open the browser, wait for the redirect.
    Returns the auth code string, or None on timeout.
    """
    parsed    = urlparse(redirect_uri)
    host      = parsed.hostname or "127.0.0.1"
    port      = parsed.port or 8080

    _CaptureHandler.captured_code = None
    server = HTTPServer((host, port), _CaptureHandler)
    server.timeout = timeout

    session = fyersModel.SessionModel(
        client_id=FYERS_APP_ID,
        secret_key=FYERS_SECRET,
        redirect_uri=redirect_uri,
        response_type="code",
        grant_type="authorization_code",
    )
    auth_url = session.generate_authcode()

    print(f"\nOpening Fyers login in your browser …\n  {auth_url}\n")
    webbrowser.open(auth_url)

    server.serve_forever()   # blocks until _CaptureHandler calls shutdown()
    return _CaptureHandler.captured_code


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_access_token() -> str:
    """
    Return a valid Fyers access token.

    Checks the token cache first; runs the full OAuth flow if the cache is
    stale (different calendar day) or missing.
    """
    today = time.strftime("%Y%m%d")

    # --- try cache ---------------------------------------------------------
    if os.path.exists(FYERS_TOKEN_FILE):
        with open(FYERS_TOKEN_FILE) as fh:
            parts = fh.read().strip().split("|", 1)
        if len(parts) == 2 and parts[0] == today:
            print("Reusing cached Fyers token.")
            return parts[1]

    # --- full OAuth flow ---------------------------------------------------
    auth_code = _capture_auth_code(FYERS_REDIRECT_URI)

    if not auth_code:
        # Fallback: ask user to paste the full redirect URL
        print(
            "Auto-capture timed out.\n"
            "Paste the full redirect URL from your browser (contains ?code=):"
        )
        redirect_url = input("> ").strip()
        params = parse_qs(urlparse(redirect_url).query)
        if "code" not in params:
            raise RuntimeError("Could not extract auth code from URL.")
        auth_code = params["code"][0]

    session = fyersModel.SessionModel(
        client_id=FYERS_APP_ID,
        secret_key=FYERS_SECRET,
        redirect_uri=FYERS_REDIRECT_URI,
        response_type="code",
        grant_type="authorization_code",
    )
    session.set_token(auth_code)
    response = session.generate_token()

    if response.get("code") != 200:
        raise RuntimeError(f"Token generation failed: {response}")

    token = response["access_token"]

    with open(FYERS_TOKEN_FILE, "w") as fh:
        fh.write(f"{today}|{token}")

    print("Fyers authentication successful.")
    return token
