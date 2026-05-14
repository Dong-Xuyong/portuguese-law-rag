Here's a complete `README.md` that documents every step to get your LexPT Portuguese legal assistant running from scratch. Save this as `README.md` in your project root (`C:\Users\Dong\Projects\portugues-law-app`).

```markdown
# 🏛️ LexPT – Portuguese Law RAG Assistant

A fully local, AI‑powered legal assistant for Portuguese consumer law.  
LexPT retrieves relevant arbitration cases, cites specific legislation, and answers questions in plain Portuguese.

**Tech Stack:**  
Dify (self‑hosted), Ollama (local LLM + embeddings), ngrok (public access), Docker, Python.

---

## 📋 Table of Contents

- [Prerequisites](#prerequisites)
- [Project Structure](#project-structure)
- [1. Install Docker & Dify](#1-install-docker--dify)
- [2. Install Ollama & Pull Models](#2-install-ollama--pull-models)
- [3. Prepare & Upload Data](#3-prepare--upload-data)
- [4. Configure LexPT Chatflow](#4-configure-lexpt-chatflow)
- [5. Expose LexPT to the Internet (Ngrok)](#5-expose-lexpt-to-the-internet-ngrok)
- [6. Usage](#6-usage)
- [Troubleshooting](#troubleshooting)
- [Next Steps](#next-steps)

---

## Prerequisites

- **Windows 10/11** with WSL2 enabled (for Docker)
- **Docker Desktop** [download](https://www.docker.com/products/docker-desktop/)
- **Ollama** [download](https://ollama.com/download/windows)
- **Ngrok** (for public access) – [sign up](https://ngrok.com) for free authtoken
- **Git** [download](https://git-scm.com/downloads)
- **Python 3.9+** (only for cleaning CSV files)

---

## Project Structure

```

Portugues Law App/
├── data/                 # Raw and processed data
├── notebooks/            # Jupyter notebooks
├── src/                  # Python source code (retrieval, agents)
├── deployments/          # Dify workflow exports
├── README.md             # This file
└── requirements.txt      # Python dependencies

```

---

## 1. Install Docker & Dify

### 1.1 Docker Desktop
- Download and install Docker Desktop from [docker.com](https://www.docker.com/products/docker-desktop/).
- Ensure WSL2 backend is enabled (Docker will prompt you during installation).
- **Restart your PC** after installation.

### 1.2 Start Dify with Docker
Open **PowerShell** and run:

```powershell
# Clone Dify into your Projects folder
git clone https://github.com/langgenius/dify.git C:\Users\Dong\Projects\dify

# Navigate to the docker directory
cd C:\Users\Dong\Projects\dify\docker

# Copy the environment configuration
Copy-Item .env.example .env

# Start all Dify services
cd C:\Users\Dong\Desktop\Projects\dify
docker compose up -d


cd C:\Users\Dong\Desktop\Projects\dify-ollama-rerank-adapter
npm start
```

> Wait a few minutes for all containers to start.  
> Access Dify at **[http://localhost:3000](http://localhost:3000)** – create your admin account.

---

## 2. Install Ollama & Pull Models

### 2.1 Install Ollama

1. Download Ollama from [ollama.com/download/windows](https://ollama.com/download/windows) and install.
2. Ollama runs in the background – check for the 🦙 icon in the system tray.

### 2.2 Pull Required Models

Open **PowerShell** and download:

```powershell
# Embedding model (for document retrieval)
ollama pull bge-m3

# LLM (for generating answers)
ollama pull llama3.1:8b

# Reranker (optional but recommended)
ollama pull dengcao/Qwen3-Reranker-8B:Q8_0
```

### 2.3 Add Models to Dify

1. In Dify, go to **Settings → Model Provider → Ollama → Add Model**.
2. Add each model with these settings:


| Model                            | Type      | Base URL                                                               |
| -------------------------------- | --------- | ---------------------------------------------------------------------- |
| `bge-m3`                         | Embedding | `http://host.docker.internal:11434`                                    |
| `llama3.1:8b`                    | LLM       | `http://host.docker.internal:11434`                                    |
| `dengcao/Qwen3-Reranker-8B:Q8_0` | Rerank    | `http://host.docker.internal:11435/v1` (after starting rerank adapter) |


For the reranker, you must first run the adapter (see below).

---

## 3. Prepare & Upload Data

### 3.1 Clean Your CSV (One-Time)

If your arbitration rulings contain many line breaks (as in `DA_VII.csv`), clean them with this Python script:

```python
import pandas as pd

df = pd.read_csv("DA_VII.csv")
df['text'] = df['text'].str.replace('\n', ' ', regex=False)
df['text'] = df['text'].str.replace(r'\s+', ' ', regex=True)
df['text'] = df['text'].str.strip()
df.to_csv("DA_VII_clean.csv", index=False, encoding="utf-8")
```

### 3.2 Upload to Dify

1. In Dify, go to **Knowledge → Create Knowledge**.
2. Upload `**DA_VII_clean.csv`**.
3. Configure chunk settings:


| Setting          | Value                              |
| ---------------- | ---------------------------------- |
| Chunk Mode       | General                            |
| Delimiter        | `ZZZZ` (or any string not in text) |
| Max Chunk Length | 512 characters                     |
| Overlap          | 50 characters                      |
| Preprocessing    | OFF (already cleaned)              |
| Index Method     | High Quality                       |
| Embedding Model  | `bge-m3`                           |
| Retrieval        | Hybrid Search, Top K=3, Score 0.5  |


1. Click **Save & Process**. Wait for embedding to complete.

### 3.3 Add Metadata (Optional)

After processing, open the document, click **Start Labeling**, and add:

- `keywords`: `consumer rights, distance selling, double refund, DL 24/2014`
- `court`: `TAC Porto`
- `case_year`: `2022`
- `legal_domain`: `consumer law`

---

## 4. Configure LexPT Chatflow

1. In Dify Studio, create a new **Chatflow** from the **"Knowledge Retrieval + Chatbot"** template.
2. Name it **LexPT**.

### 4.1 Connect Knowledge Base

- Click the **"Knowledge Retrieval"** node.
- Add your knowledge base (`DA_VII_clean.csv`).
- Set **Top K = 3**, **Score Threshold = 0.5**.

### 4.2 Set Up the LLM

- Click the **"LLM"** node.
- **Model**: `llama3.1:8b` (local) or `gpt-4o-mini` (cloud).
- **Context**: `Knowledge Retrieval / result`
- **System Prompt**:
  ```
  You are LexPT, a Portuguese legal assistant specializing in consumer law.
  Use ONLY the provided context to answer the question. If the context doesn't contain the answer, say "Não encontrei informação suficiente na base de dados jurídica."
  Follow these rules:
  1. Cite the specific law/article from the context (e.g., "art. 12º, nº 6, do DL 24/2014")
  2. Explain in plain, accessible Portuguese
  3. Include a brief disclaimer: "Esta informação não substitui aconselhamento jurídico profissional."
  Context: {context}
  ```
- **Temperature**: 0.2 (for factual answers)
- **Context Size**: 8192

### 4.3 Add the Reranker (Optional)

To improve retrieval accuracy:

1. Run the rerank adapter (in PowerShell, from any folder):
  ```powershell
   git clone https://github.com/jtianling/dify-ollama-rerank-adapter.git C:\Users\Dong\Projects\ollama-rerank-adapter
   cd C:\Users\Dong\Projects\ollama-rerank-adapter
   npm install
   $env:OLLAMA_MODEL = "dengcao/Qwen3-Reranker-8B:Q8_0"
   npm start
  ```
2. In Dify, go to **Settings → Model Provider → OpenAI-API-compatible → Add Model**:
  - **Model Type**: Rerank
  - **Model Name**: `dengcao/Qwen3-Reranker-8B:Q8_0`
  - **API Base URL**: `http://host.docker.internal:11435/v1`
  - **API Key**: `ollama`
3. In the LexPT chatflow, select this reranker in the **Knowledge Retrieval** node.

### 4.4 Publish

Click **Publish** and then **Run App** to get the local URL.

---

## 5. Expose LexPT to the Internet (Ngrok)

### 5.1 Install and Configure Ngrok

```powershell
winget install "ngrok" --source msstore
# After installation, close and reopen PowerShell
ngrok config add-authtoken YOUR_NGROK_AUTHTOKEN
```

Get your authtoken from [https://dashboard.ngrok.com/get-started/your-authtoken](https://dashboard.ngrok.com/get-started/your-authtoken).

### 5.2 Start the Tunnel

```powershell
ngrok http 3000
```

You'll see a public URL like `https://xxxx.ngrok-free.app`. Open that link on your phone to access LexPT from anywhere.

> ⚠️ If Dify is not reachable, add `ports: - "3000:3000"` to the `web` service in `docker-compose.yaml` and run `docker compose up -d web`.

---

## 6. Usage

- Access locally: `http://localhost:3000`
- Access from anywhere: `https://xxxx.ngrok-free.app` (link changes each time you restart ngrok)
- Ask questions in Portuguese, such as:
  - *"Comprei um televisor online, paguei e nunca recebi. Quais os meus direitos?"*
  - *"O que diz a lei sobre devolução em dobro?"*

LexPT will retrieve relevant arbitration cases and provide answers with citations.

---

## Troubleshooting

### Ollama model fails to pull

- Ensure Ollama is running (`ollama list`).
- Check your internet connection; some models are large.

### "Connection refused" for Ollama in Dify

- Use `http://host.docker.internal:11434` as the base URL.
- Verify the Ollama service is running on Windows (system tray).

### Knowledge base embedding fails

- Chunk size must be ≤ 512 characters.
- Use a delimiter that doesn't exist in the text (e.g., `ZZZZ`).
- Turn OFF "Replace consecutive spaces" if the CSV is already cleaned.

### Ngrok "ERR_NGROK_8012"

- The Dify web service is not exposed on port 3000.
- Add `ports: - "3000:3000"` to the `web` service in `docker-compose.yaml` and restart.

### Reranker not working

- Ensure the adapter is running (`npm start` in the adapter folder).
- The base URL must be `http://host.docker.internal:11435/v1`.

---

## Next Steps

- **Add more laws** – upload additional CSV files with different legal domains.
- **Start Prompt Engineering** – improve the system prompt with `dair-ai/Prompt-Engineering-Guide`.
- **Add user memory** – integrate `mem0ai/mem0` to remember past conversations.
- **Upgrade retrieval** – replace Dify's built‑in RAG with `HKUDS/LightRAG` for knowledge‑graph reasoning.
- **Production deployment** – use `google/adk-python` or `tensorzero/tensorzero` for scaling.

---

## License

This project is for educational purposes. All legal information is provided by the CICAP arbitration center and public Portuguese legislation.

---

🚀 **LexPT – Making Portuguese law accessible to everyone.**

```

This README captures everything you've built. Save it, commit it, and you have a complete, reproducible documentation of your project. Let me know if you'd like screenshots or a diagram added later. Now, share your assistant with the world!
```

