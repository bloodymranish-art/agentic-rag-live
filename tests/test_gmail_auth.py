"""Gmail token handling: an expired/revoked token must lead to a clear error
(agent runs) or a fresh browser login (gmail_auth.py), never a crash."""
import json

import pytest
from google.auth.exceptions import RefreshError
from google.oauth2.credentials import Credentials

import config
import gmail_auth


@pytest.fixture
def dead_token(tmp_path, monkeypatch):
    token = tmp_path / "token.json"
    token.write_text(json.dumps({
        "token": "old-access-token",
        "refresh_token": "revoked",
        "token_uri": "https://oauth2.googleapis.com/token",
        "client_id": "id",
        "client_secret": "secret",
        "scopes": gmail_auth.SCOPES,
        "expiry": "2020-01-01T00:00:00Z",
    }))
    monkeypatch.setattr(config, "GMAIL_TOKEN_PATH", str(token))

    def refresh_fails(self, request):
        raise RefreshError("invalid_grant: Bad Request")

    monkeypatch.setattr(Credentials, "refresh", refresh_fails)
    return token


def test_dead_token_without_browser_gives_clear_error(dead_token):
    with pytest.raises(gmail_auth.GmailAuthError, match="gmail_auth.py"):
        gmail_auth.get_gmail_credentials(allow_browser=False)


def test_missing_token_without_browser_gives_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "GMAIL_TOKEN_PATH", str(tmp_path / "nope.json"))
    with pytest.raises(gmail_auth.GmailAuthError):
        gmail_auth.get_gmail_credentials(allow_browser=False)


def test_dead_token_with_browser_falls_back_to_fresh_login(dead_token, monkeypatch):
    class FakeCreds:
        def to_json(self):
            return '{"token": "fresh"}'

    class FakeFlow:
        @staticmethod
        def from_client_secrets_file(path, scopes):
            return FakeFlow()

        def run_local_server(self, port=0):
            return FakeCreds()

    monkeypatch.setattr(gmail_auth, "InstalledAppFlow", FakeFlow)
    creds = gmail_auth.get_gmail_credentials(allow_browser=True)
    assert isinstance(creds, FakeCreds)
    assert json.loads(dead_token.read_text()) == {"token": "fresh"}
