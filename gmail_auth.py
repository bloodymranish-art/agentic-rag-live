"""
OAuth setup for Gmail API access.

Run once on your own machine — it opens a browser for you to log in and
grant read-only access, then saves the token (GMAIL_TOKEN_PATH, default
token.json) which later runs reuse and refresh automatically.

On a server / in Docker there is no browser: set GMAIL_ALLOW_BROWSER_AUTH=false
and copy the token.json you created locally into the container's secrets
folder (see DEPLOY.md). Where secrets are settings rather than files
(Streamlit Community Cloud), put the token's JSON text in GMAIL_TOKEN_JSON.

If login keeps "expiring" after about a week: your OAuth app is in Testing
mode, where Google expires refresh tokens after 7 days. Just re-run this
script (see DEPLOY.md, step 0, for why publishing isn't a quick fix).
"""
import json
import os

from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow

import config

SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]


class GmailAuthError(RuntimeError):
    """No usable Gmail token and no way to log in interactively."""


def _save_token(creds: Credentials) -> None:
    try:
        with open(config.GMAIL_TOKEN_PATH, "w") as token:
            token.write(creds.to_json())
    except OSError:
        # Read-only secrets mount in Docker: the refreshed token still works
        # in memory, and the refresh token on disk stays valid.
        pass


def get_gmail_credentials(allow_browser: bool | None = None) -> Credentials:
    """
    Return valid Gmail credentials, refreshing the saved token if needed.

    allow_browser: may we open a browser for a fresh login if the token is
    missing, expired or revoked? Defaults to config.GMAIL_ALLOW_BROWSER_AUTH.
    The MCP server passes False so an agent run never blocks on a login page.
    """
    if allow_browser is None:
        allow_browser = config.GMAIL_ALLOW_BROWSER_AUTH

    from_setting = bool(config.GMAIL_TOKEN_JSON.strip())
    creds = None
    if from_setting:
        try:
            info = json.loads(config.GMAIL_TOKEN_JSON)
        except json.JSONDecodeError as e:
            raise GmailAuthError(
                "GMAIL_TOKEN_JSON is not valid JSON: paste the whole contents of token.json."
            ) from e
        creds = Credentials.from_authorized_user_info(info, SCOPES)
    elif os.path.exists(config.GMAIL_TOKEN_PATH):
        creds = Credentials.from_authorized_user_file(config.GMAIL_TOKEN_PATH, SCOPES)

    if creds and creds.valid:
        return creds

    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
            if not from_setting:  # the setting stays the source of truth
                _save_token(creds)
            return creds
        except RefreshError:
            # Refresh token expired or revoked ("invalid_grant") — a fresh
            # login is the only fix. Fall through instead of crashing.
            creds = None

    if from_setting:
        raise GmailAuthError(
            "Gmail login needed: the token in GMAIL_TOKEN_JSON is expired or revoked. "
            "Run `uv run python gmail_auth.py` on your own machine, then update the "
            "GMAIL_TOKEN_JSON secret (see DEPLOY.md)."
        )

    if not allow_browser:
        raise GmailAuthError(
            f"Gmail login needed: the token at {config.GMAIL_TOKEN_PATH!r} is missing, "
            "expired or revoked. Run `uv run python gmail_auth.py` on your own machine "
            "(and copy the new token.json to the server's secrets/ folder if deployed)."
        )

    flow = InstalledAppFlow.from_client_secrets_file(config.GMAIL_CREDENTIALS_PATH, SCOPES)
    creds = flow.run_local_server(port=0)
    _save_token(creds)
    return creds


if __name__ == "__main__":
    get_gmail_credentials(allow_browser=True)
    print(f"Gmail auth successful. Token saved to {config.GMAIL_TOKEN_PATH}.")
