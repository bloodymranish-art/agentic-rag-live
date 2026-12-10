"""
Write the contents of the "Secrets" box for Streamlit Community Cloud.

Collects your keys from .env, your Gmail token (token.json) and the app
password (secrets/cloud.env, created on first run), adds the cloud-only
settings, and writes TOML to secrets/streamlit_secrets.toml (git-ignored).
Open that file, copy everything, and paste it into the app's
Settings -> Secrets on share.streamlit.io.

Re-run it after `uv run python gmail_auth.py` (weekly while the Google OAuth
app is in Testing mode, see DEPLOY.md) and paste again.

    uv run python make_streamlit_secrets.py
"""
import json
import secrets as pysecrets
from pathlib import Path

from dotenv import dotenv_values

import config

HERE = Path(__file__).parent
OUT = HERE / "secrets" / "streamlit_secrets.toml"
CLOUD_ENV = HERE / "secrets" / "cloud.env"

# Settings that only make sense on Streamlit Community Cloud.
CLOUD_SETTINGS = {
    "REDIS_URL": "memory://",              # no Redis server there: in-app memory
    "CHROMA_PATH": "/tmp/chroma_data",     # temporary disk: index rebuilt on start
    "RUN_LOG_PATH": "/tmp/run_logs.jsonl",
    "BUILD_INDEX_ON_START": "true",
    "GMAIL_ALLOW_BROWSER_AUTH": "false",
}


def app_password(path: Path = CLOUD_ENV) -> str:
    """The cloud app's password, kept in secrets/cloud.env so it stays the same."""
    saved = dotenv_values(path).get("APP_PASSWORD") if path.exists() else None
    if saved:
        return saved
    password = pysecrets.token_urlsafe(12)
    path.parent.mkdir(exist_ok=True)
    path.write_text(f"APP_PASSWORD={password}\n")
    return password


def build_secrets(env: dict, token_json: str, password: str) -> dict:
    values = {key: value for key, value in env.items() if value}
    values.update(CLOUD_SETTINGS)
    values["APP_PASSWORD"] = password
    values["GMAIL_TOKEN_JSON"] = token_json
    return values


def to_toml(values: dict) -> str:
    # JSON's string escaping is valid TOML basic-string escaping.
    lines = ["# Paste into Streamlit Community Cloud -> your app -> Settings -> Secrets"]
    lines += [f"{key} = {json.dumps(str(value))}" for key, value in values.items()]
    return "\n".join(lines) + "\n"


def main() -> None:
    token_path = Path(config.GMAIL_TOKEN_PATH)
    if not token_path.is_absolute():
        token_path = HERE / token_path
    token_json = json.dumps(json.loads(token_path.read_text()))  # validate + one line

    values = build_secrets(dotenv_values(HERE / ".env"), token_json, app_password())
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(to_toml(values))
    print(f"Wrote {len(values)} settings to {OUT}")
    print("Open it, copy everything, and paste it into your app's Secrets on share.streamlit.io.")


if __name__ == "__main__":
    main()
