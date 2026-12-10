# Deploying to AWS (EC2 + Docker Compose + GitHub Actions)

```
git push main ─▶ GitHub Actions: tests ─▶ build image ─▶ push to GHCR
                                                  └─▶ SSH to EC2: docker compose pull && up -d
EC2:  Caddy (HTTPS :443) ─▶ Streamlit app :8501 ─▶ Redis
```

One small VM running three containers. Cheap, simple, and every piece is
something you can explain in an interview.

> ⚠️ **This app reads a real inbox.** Use a separate demo Gmail account and a
> demo Jira project with fake data, and always set `APP_PASSWORD`.

---

## 0. Gmail login that doesn't expire every week

If your Google OAuth app is in **Testing** mode, Google expires its refresh tokens
after **7 days** (you'll see `invalid_grant`). Fine on a laptop, broken on a server.

1. Google Cloud Console → **Google Auth Platform → Audience** (older UI: *APIs & Services → OAuth consent screen*)
2. Publishing status: **Testing → Publish app → In production**
3. Re-run `uv run python gmail_auth.py` to get a new long-lived `token.json`.
   Google will show *"Google hasn't verified this app"*. That's expected for a
   personal project: click **Advanced → Go to (app name)**.

## 1. Run it in Docker locally first

```bash
cp .env.example .env            # fill in keys (or reuse your existing .env)
mkdir secrets
cp credentials.json token.json secrets/   # token.json comes from: uv run python gmail_auth.py
docker compose up --build
```

Open http://localhost:8501. If this works, the server will too.

---

## 2. AWS: create the server (console, ~10 min)

1. **Billing alarm first:** Billing → Budgets → create a monthly cost budget (e.g. $10) with email alerts.
2. **EC2 → Launch instance**
   - AMI: **Ubuntu 24.04 LTS**
   - Type: **t3.small** (2 GB RAM). `t3.micro` (1 GB) may run out of memory with Streamlit + Chroma.
   - Key pair: create one, download the `.pem` file
   - Security group inbound rules: **SSH 22 from My IP only**, **HTTP 80** and **HTTPS 443** from anywhere
   - Storage: 20 GB gp3
3. **Elastic IP:** EC2 → Elastic IPs → allocate → associate with the instance (so the IP doesn't change on reboot).

## 3. Prepare the server (once)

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

## 4. Automatic deploys from GitHub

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

## 5. Nightly memory consolidation

On the server: `crontab -e` and add:

```
0 2 * * * cd /home/ubuntu/agentic-rag-live && docker compose exec -T app python consolidate_memory.py >> consolidation.log 2>&1
```

## 6. Operating it

| Task | Command |
|---|---|
| Logs | `docker compose logs -f app` |
| Restart | `docker compose --profile prod restart app` |
| Status / health | `docker compose ps` |
| Gmail token expired/revoked (`invalid_grant`) | publish the OAuth app (step 0), re-run `gmail_auth.py` on your laptop, `scp` the new `token.json` into `secrets/`, then `docker compose restart app` |
| Stop paying | stop (or terminate) the instance **and** release the Elastic IP |

## Next steps (good interview talking points)

- Push images to **Amazon ECR** instead of GHCR, using GitHub OIDC (no long-lived AWS keys)
- Move secrets to **AWS Secrets Manager / SSM Parameter Store**
- Replace SSH deploys with **SSM Run Command**
- Move to **ECS Fargate + ElastiCache** when you need zero-downtime deploys
- Run `evals/run_evals.py` in CI against a demo dataset and fail the build if scores drop
