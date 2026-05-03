# Dify setup (optional frontend)

[Dify](https://dify.ai) is a **separate product**: chat UI, workflow canvas, and optional mobile web access live **in Dify’s dashboard**, not in this repository. You do **not** vendor Dify source code here.

What you keep in git is only:

| Location | Purpose |
|----------|---------|
| `deployments/dify_workflow.yml` | Workflow **export** from Dify (your visual pipeline + tool calls). Replace the placeholder with a real export when ready. |
| This file | How to wire Dify to **your** API (local or deployed). |

Official references:

- **Product / sign-in (web):** [https://dify.ai](https://dify.ai)
- **Documentation:** [https://docs.dify.ai](https://docs.dify.ai)

## 1. Choose where Dify runs

- **Dify Cloud** — fastest to try; create an account on the site above.
- **Self-hosted (local or server)** — use **Docker Compose** (recommended) per [Deploy Dify with Docker Compose](https://docs.dify.ai/getting-started/install-self-hosted/docker-compose).

Your Python RAG/API (`src/api/`, etc.) stays **your backend**. Dify sits **in front** of it as the orchestration and UX layer.

## 2. Run Dify locally (self-hosted)

Official guide: [Deploy Dify with Docker Compose](https://docs.dify.ai/getting-started/install-self-hosted/docker-compose).

### Prerequisites

- **Docker Desktop** with **WSL 2** backend on Windows ([install guide](https://docs.docker.com/desktop/windows/install/)).
- Roughly **2+ CPU cores** and **4+ GiB RAM** for the stack (more is smoother).
- Keep the Dify clone and Docker volumes on the **Linux filesystem** (WSL) if Docker warns about Windows bind mounts.

### Steps (run in PowerShell or WSL)

Clone **outside** this repo (do not nest `langgenius/dify` inside `Portugues Law app`):

```powershell
cd $HOME\Desktop
git clone https://github.com/langgenius/dify.git
cd dify\docker
copy .env.example .env
docker compose up -d
```

Check containers:

```powershell
docker compose ps
```

### Open the app

1. First-time setup: [http://localhost/install](http://localhost/install)
2. After admin setup: [http://localhost](http://localhost)

(Nginx in the compose file maps **80** / **443**; if something else uses port 80, change ports in `docker/.env` or stop the conflicting service — see Dify [environment variables](https://docs.dify.ai/en/self-host/configuration/environments).)

### Stop / restart

```powershell
cd $HOME\Desktop\dify\docker
docker compose down
docker compose up -d
```

If `docker` is not recognized, install **Docker Desktop**, restart the terminal, and confirm `docker --version` works before running the steps above.

## 3. Build the workflow in Dify

1. In Dify Studio, create an **app** (e.g. Chatbot or Workflow).
2. Add nodes that match your stack: **HTTP Request** / **Tool** nodes that call your FastAPI (or future agent) endpoints.
3. Store secrets (API keys, bearer tokens) in **Dify’s environment variables**, not in this repo.

## 4. Export into this repo

1. Use Dify’s **export** / **DSL** (or equivalent) for your workflow, per your Dify version’s UI.
2. Save the exported file as **`deployments/dify_workflow.yml`** (or commit the JSON export alongside if your version only exports JSON — then add a short note in the README and keep one canonical filename for the team).

Overwrite the placeholder `_meta` block in `dify_workflow.yml` when you commit a real export.

## 5. Point Dify at a local API

Typical dev loop:

1. Run your API on localhost, e.g. `uvicorn src.api.main:app --reload --app-dir .` (extend routes as you add RAG).
2. If Dify Cloud cannot reach `localhost`, use a tunnel (ngrok, Cloudflare Tunnel, etc.) and set that **public HTTPS URL** in the HTTP node.
3. Self-hosted Dify on the same machine as your API can often call `http://host.docker.internal:8000` (Docker) or your LAN IP — see Dify’s networking docs.

## 6. Production

- Deploy your API behind HTTPS with auth.
- In Dify, point tool URLs to that base URL and rotate credentials via Dify’s secret management.

Nothing else in this codebase is required for Dify’s UI or mobile experience; those stay entirely inside Dify.
