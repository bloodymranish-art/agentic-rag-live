"""The Secrets box generated for Streamlit Community Cloud must be valid TOML
that round-trips every value exactly (the Gmail token is JSON with quotes)."""
import json
import tomllib

import make_streamlit_secrets as mss


def test_toml_round_trips_values():
    token = json.dumps({"token": "a\"b", "refresh_token": "r/1", "scopes": ["x"]})
    env = {"GOOGLE_API_KEY": "key=with=equals", "JIRA_URL": "https://x.atlassian.net", "EMPTY": ""}
    values = mss.build_secrets(env, token, "pw-123")

    parsed = tomllib.loads(mss.to_toml(values))

    assert parsed["GOOGLE_API_KEY"] == "key=with=equals"
    assert json.loads(parsed["GMAIL_TOKEN_JSON"]) == json.loads(token)
    assert parsed["APP_PASSWORD"] == "pw-123"
    assert parsed["REDIS_URL"] == "memory://"
    assert parsed["GMAIL_ALLOW_BROWSER_AUTH"] == "false"
    assert "EMPTY" not in parsed


def test_app_password_is_created_once_then_reused(tmp_path):
    path = tmp_path / "cloud.env"
    first = mss.app_password(path)
    assert len(first) >= 16
    assert mss.app_password(path) == first
