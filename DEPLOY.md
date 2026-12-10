# Deploying

Two ways to put the app online:

| | A. Streamlit Community Cloud | B. AWS EC2 |
|---|---|---|
| Cost | Free | Free plan: $100 credit for 6 months, then paid |
| Card needed | No (sign in with GitHub) | Yes, to verify (₹2 refundable check) |
| What runs | `app.py`, straight from GitHub | The Docker image + Redis + Caddy |
| Memory and history index | In the app, rebuilt on each restart | Kept on disk (Redis + Chroma volumes) |
| Idle behaviour | Sleeps after 12 h without visitors | Always on |
| Redeploys | On every push to `main` | GitHub Actions over SSH |

> ⚠️ **This app reads a real inbox.** Use a separate demo Gmail account and a
> demo Jira project with fake data, and always set `APP_PASSWORD`.

---

## 0. Gmail login expires every 7 days (Testing mode)

While the Google OAuth app is in **Testing** mode, Google expires its refresh
tokens after **7 days**. The agent then reports *"Gmail login needed"* (`invalid_grant`).

**Fix:** re-run `uv run python gmail_auth.py` on your laptop and approve in the
browser. Google shows *"Google hasn't verified this app"*, which is expected for
your own app, so click **Continue**. Then copy the new `token.json` to `secrets/`
(and to the server, see the table in step 6). Do this before demos.

On **Streamlit Community Cloud**, run `uv run python make_streamlit_secrets.py`
afterwards and paste the file into the app's **Settings → Secrets** again.

**Why not publish the app?** Setting it to *In production* removes the 7-day
limit, but Google only enables **Publish app** once the Branding page has a
real, public **home page, privacy policy and terms of service**. That check runs
on Google's side, and placeholder links don't pass it. For a personal or
portfolio project, staying in Testing is the pragmatic choice. Publish once you
have those pages, for example on a GitHub Pages site.

## A. Free: Streamlit Community Cloud (no card)

Community Cloud runs `app.py` from your GitHub repo and installs packages from
`uv.lock`. It has no Redis server and no permanent disk, so three settings
adapt the app (the generator below adds them for you):

- `REDIS_URL=memory://`: memory uses an in-process store (fakeredis) instead of Redis.
- `BUILD_INDEX_ON_START=true`: after login, the historical index is rebuilt in a
  background thread (a few minutes on the Gemini free tier). The sidebar shows progress.
- `GMAIL_TOKEN_JSON`: the Gmail token as text, since there is no `token.json` file.

Secrets are pasted as TOML; `app.py` copies them into environment variables
before `config.py` loads, so the code reads settings the same way everywhere.

1. **Make the Secrets text** (your keys from `.env`, the Gmail token, an app
   password kept in `secrets/cloud.env`, plus the cloud settings):
   ```bash
   uv run python make_streamlit_secrets.py   # writes secrets/streamlit_secrets.toml (git-ignored)
   ```
2. **Create the app:** sign in at [share.streamlit.io](https://share.streamlit.io)
   with GitHub → **Create app** → deploy from GitHub: your `agentic-rag-live`
   repo, branch `main`, main file `app.py`. Pick the app URL.
3. **Advanced settings:** Python version **3.13** (the project needs 3.13+), and
   paste the whole `secrets/streamlit_secrets.toml` into **Secrets**. Deploy.
4. The first start installs packages (a few minutes). Log in with the
   `APP_PASSWORD` from `secrets/cloud.env`.

Every push to `main` redeploys the app. To change a secret later: the app's
**⋮ → Settings → Secrets**.

---

## B. AWS (EC2 + Docker Compose + GitHub Actions)

```
git push main ─▶ GitHub Actions: tests ─▶ build image ─▶ push to GHCR
                                                  └─▶ SSH to EC2: docker compose pull && up -d
EC2:  Caddy (HTTPS :443) ─▶ Streamlit app :8501 ─▶ Redis
```

One small VM running three containers, and every piece is something you can
explain in an interview. A new AWS account's Free plan covers a `t3.micro`
(enough: the app peaks around 310 MB) for 6 months, but signing up needs a
card or UPI for verification.

### 1. Run it in Docker locally first

```bash
cp .env.example .env            # fill in keys (or reuse your existing .env)
mkdir secrets
cp credentials.json token.json secrets/   # token.json comes from: uv run python gmail_auth.py
docker compose up --build
```

Open http://localhost:8501. If this works, the server will too.

---

### 2. AWS: create the server (console, ~10 min)

1. **Billing alarm first:** Billing → Budgets → create a monthly cost budget (e.g. $10) with email alerts.
2. **EC2 → Launch instance**
   - AMI: **Ubuntu 24.04 LTS**
   - Type: **t3.small** (2 GB RAM). `t3.micro` (1 GB) may run out of memory with Streamlit + Chroma.
   - Key pair: create one, download the `.pem` file
   - Security group inbound rules: **SSH 22 from My IP only**, **HTTP 80** and **HTTPS 443** from anywhere
   - Storage: 20 GB gp3
3. **Elastic IP:** EC2 → Elastic IPs → allocate → associate with the instance (so the IP doesn't change on reboot).

### 3. Prepare the server (once)

```bash
ssh -i your-key.pem ubuntu@<ELASTIC_IP>

# Docker
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker ubuntu && exit     # log out and back in for the group to apply

# Code + secrets
git clone https://github.com/<you>/agentic-rag-live.git
cd agentic-rag-live
mkdir secrets
nano .env            # paste your .env, plus APP_PASSWORD=... and DOMAIN=...
```

Copy the Gmail OAuth files **from your laptop** (never commit them):

```bash
scp -i your-key.pem credentials.json token.json ubuntu@<ELASTIC_IP>:~/agentic-rag-live/secrets/
```

**DOMAIN:** if you don't own a domain, use the free `sslip.io` hostname for your IP:
for `13.234.5.6` set `DOMAIN=13-234-5-6.sslip.io`. Caddy gets a real HTTPS certificate for it automatically.

First start (builds on the server):

```bash
docker compose --profile prod up -d --build
docker compose logs -f app
```

Open `https://<DOMAIN>`. You should see the password screen.

(Optional) build the historical index on the server:

```bash
docker compose exec app python build_historical_index.py
```

### 4. Automatic deploys from GitHub

The workflow in `.github/workflows/ci-cd.yml` already runs tests and builds the
image on every push. To let it deploy:

1. **Make the image pullable:** after the first push to `main`, go to your GitHub profile →
   Packages → `agentic-rag-live` → Package settings → change visibility to **Public**
   (the image has no secrets in it). Or keep it private and on the server run
   `docker login ghcr.io` with a token that has `read:packages`.
2. **Repository secrets** (Settings → Secrets and variables → Actions → *Secrets*):
   - `EC2_HOST` = your Elastic IP
   - `EC2_USER` = `ubuntu`
   - `EC2_SSH_KEY` = full contents of your `.pem` file
3. **Repository variable** (same page → *Variables*): `DEPLOY_ENABLED` = `true`
4. **SSH from GitHub:** GitHub's runners use changing IPs. Either allow port 22 from
   anywhere (key-only login, keep the `.pem` secret), or, better, look into
   AWS SSM Session Manager later.

Push to `main` → tests → image → deployed. 🎉

### 5. Nightly memory consolidation

On the server: `crontab -e` and add:

```
0 2 * * * cd /home/ubuntu/agentic-rag-live && docker compose exec -T app python consolidate_memory.py >> consolidation.log 2>&1
```

### 6. Operating it

| Task | Command |
|---|---|
| Logs | `docker compose logs -f app` |
| Restart | `docker compose --profile prod restart app` |
| Status / health | `docker compose ps` |
| Gmail token expired (`invalid_grant`, every 7 days in Testing mode) | re-run `gmail_auth.py` on your laptop (step 0), `scp` the new `token.json` into `secrets/`, then `docker compose restart app` |
| Stop paying | stop (or terminate) the instance **and** release the Elastic IP |

## Next steps (good interview talking points)

- Push images to **Amazon ECR** instead of GHCR, using GitHub OIDC (no long-lived AWS keys)
- Move secrets to **AWS Secrets Manager / SSM Parameter Store**
- Replace SSH deploys with **SSM Run Command**
- Move to **ECS Fargate + ElastiCache** when you need zero-downtime deploys
- Run `evals/run_evals.py` in CI against a demo dataset and fail the build if scores drop
