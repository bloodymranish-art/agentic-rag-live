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


# --- Token supplied as a setting (GMAIL_TOKEN_JSON, e.g. Streamlit Cloud) ---

def _token_info(expiry: str) -> dict:
    return {
        "token": "access-token",
        "refresh_token": "refresh-token",
        "token_uri": "https://oauth2.googleapis.com/token",
        "client_id": "id",
        "client_secret": "secret",
        "scopes": gmail_auth.SCOPES,
        "expiry": expiry,
    }


def test_token_from_setting_is_used_without_a_file(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "GMAIL_TOKEN_PATH", str(tmp_path / "nope.json"))
    monkeypatch.setattr(config, "GMAIL_TOKEN_JSON", json.dumps(_token_info("2099-01-01T00:00:00Z")))
    creds = gmail_auth.get_gmail_credentials(allow_browser=False)
    assert creds.token == "access-token"
    assert not (tmp_path / "nope.json").exists()


def test_expired_token_from_setting_refreshes_without_writing_a_file(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "GMAIL_TOKEN_PATH", str(tmp_path / "token.json"))
    monkeypatch.setattr(config, "GMAIL_TOKEN_JSON", json.dumps(_token_info("2020-01-01T00:00:00Z")))

    def refresh_ok(self, request):
        self.token = "new-access-token"
        self.expiry = None

    monkeypatch.setattr(Credentials, "refresh", refresh_ok)
    creds = gmail_auth.get_gmail_credentials(allow_browser=False)
    assert creds.token == "new-access-token"
    assert not (tmp_path / "token.json").exists()


def test_revoked_token_from_setting_says_to_update_the_secret(monkeypatch):
    monkeypatch.setattr(config, "GMAIL_TOKEN_JSON", json.dumps(_token_info("2020-01-01T00:00:00Z")))

    def refresh_fails(self, request):
        raise RefreshError("invalid_grant: Bad Request")

    monkeypatch.setattr(Credentials, "refresh", refresh_fails)
    with pytest.raises(gmail_auth.GmailAuthError, match="GMAIL_TOKEN_JSON"):
        gmail_auth.get_gmail_credentials(allow_browser=True)  # never opens a browser


def test_malformed_token_setting_gives_clear_error(monkeypatch):
    monkeypatch.setattr(config, "GMAIL_TOKEN_JSON", "{not json")
    with pytest.raises(gmail_auth.GmailAuthError, match="not valid JSON"):
        gmail_auth.get_gmail_credentials(allow_browser=False)
