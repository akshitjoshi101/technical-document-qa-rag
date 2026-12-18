# How to Run the Technical Document Q&A Web App

This guide covers the complete local setup and the browser-based frontend. Commands are provided for Windows PowerShell and macOS/Linux.

## 1. Prerequisites

- Python 3.10+ (use a version supported by the dependencies in `requirements.txt`).
- Internet access for installing Python packages, downloading the local FastEmbed models on first use, and calling the configured LLM provider.
- An API key for an OpenAI-compatible chat-completions provider.
- Text-based PDF files to upload.

## 2. Open the project folder

Open PowerShell (Windows) or a terminal (macOS/Linux), then change directory to the folder containing `rag_prototype.py`.

```powershell
# Example only — replace this with the folder where you extracted/cloned the project
cd "C:\path\to\technical-document-qa-rag"
```

```bash
# macOS/Linux example
cd /path/to/technical-document-qa-rag
```

## 3. Create and activate a virtual environment

Create it once:

```bash
python -m venv .venv
```

Activate it:

**Windows PowerShell**
```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run the following for your current Windows user, then activate again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

**Windows Command Prompt**
```bat
.venv\Scripts\activate.bat
```

**macOS/Linux**
```bash
source .venv/bin/activate
```

When active, your terminal prompt usually begins with `(.venv)`. To leave the environment later:

```bash
deactivate
```

## 4. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If installation fails, check that the virtual environment is active and that you are using a supported Python version.

## 5. Configure environment variables

Create your local `.env` file:

**Windows PowerShell**
```powershell
Copy-Item .env.example .env
notepad .env
```

**macOS/Linux**
```bash
cp .env.example .env
nano .env
```

Set at least the following values:

```dotenv
LLM_API_KEY=your-provider-api-key
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=openai/gpt-oss-120b
SECRET_KEY=replace-with-a-long-random-secret
```

- `LLM_API_KEY`: API key from your chosen provider.
- `LLM_BASE_URL`: OpenAI-compatible API base URL.
- `LLM_MODEL`: model identifier supported by that provider.
- `SECRET_KEY`: random secret used to sign the browser session cookie. Use a long, unpredictable value.

The example defaults are configured for a Groq-compatible endpoint. Provider availability, model names, rate limits, and pricing/free-tier policies can change; check your provider's current documentation.

**Important:** `.env` contains secrets and must never be committed to Git. The repository `.gitignore` excludes it.

## 6. Start the backend and frontend

The frontend is served by FastAPI; there is no separate Node.js build step.

From the project root, with `.venv` active:

```bash
python -m rag_prototype serve
```

Expected local address:

```text
http://127.0.0.1:8000
```

Open that address in your browser. Keep the terminal running while using the app. Stop the server with `Ctrl+C`.

Optional: choose another port:

```bash
python -m rag_prototype serve --port 8001
```

Then open `http://127.0.0.1:8001`.

## 7. Use the frontend

### A. Create an account

1. Open the local URL.
2. Select **Register**.
3. Choose a username (3–32 letters, digits, dots, dashes, or underscores).
4. Choose a password of at least 8 characters and confirm it.
5. Registration signs you in automatically.

### B. Upload documents

1. Select **Documents** in the top navigation.
2. Choose one or more PDF files.
3. Click **Upload**.
4. Wait for the status to change from queued/processing to `indexed`.
5. The table shows each document's status, page count, and indexed chunk count.

The app accepts PDFs up to 25 MB each and limits each account to 100 document records. Scanned PDFs without an embedded text layer are not OCR-processed and may produce no usable text.

### C. Ask questions

1. Select **Ask**.
2. Enter a question about the uploaded documents (up to 500 characters).
3. Click **Ask**.
4. Review:
   - the answer status and answer text;
   - numbered source citations;
   - the retrieved chunks, including source/page information;
   - retrieval and answer-quality metrics when available.

If the evidence is not sufficiently relevant, the system may rewrite the query once and retry, or refuse to answer. A technical/provider failure is shown as an error rather than a successful grounded answer.

### D. Manage documents and sign out

- Return to **Documents** to see indexing status or delete an indexed document.
- Select **Log out** in the top navigation to clear the current session.
- Each web account has a separate document scope. A new web account must upload its own PDFs.

## 8. Add PDFs for command-line ingestion (optional)

The `docs/` directory is intentionally empty in the GitHub repository because source PDFs may be private or copyrighted. Add PDFs locally, then run:

```bash
python -m rag_prototype ingest docs --user demo
python -m rag_prototype docs --user demo
```

Ask from the CLI:

```bash
python -m rag_prototype ask "What does the document say about maintenance intervals?" --user demo
```

The CLI user's index (`demo`) is separate from the index belonging to any account in the web app.

## 9. Local model downloads

On first embedding or reranking use, FastEmbed downloads the configured model files and stores them under:

```text
models/fastembed/
```

The download is automatic. The cache is excluded from Git because it is generated, can be large, and is machine-specific. The `models/` directory is included in the repository only as an empty placeholder.

## 10. Run tests and optional checks

Run the test suite:

```bash
python -m pytest tests -q
```

Check the configured LLM connection:

```bash
python -m rag_prototype llm-test
```

Run the evaluation pipeline:

```bash
python -m rag_prototype eval --user demo
```

The LLM-enabled evaluation makes repeated external model calls and may consume provider quota:

```bash
python -m rag_prototype eval --user demo --with-llm
```

## 11. Troubleshooting

| Symptom | What to check |
|---|---|
| `Activate.ps1 cannot be loaded` | Apply the PowerShell execution-policy command in section 3, then activate again. |
| `LLM_API_KEY is not set` | Confirm `.env` exists in the project root and contains a valid key; restart the server after editing it. |
| Provider authentication error | Check the API key, base URL, and model name with the provider. |
| Provider rate-limit error | Wait and retry; provider quotas are independent of the app's per-user request limit. |
| `409 Upload at least one PDF` | Upload a PDF from the Documents page and wait for indexing to finish. |
| Upload rejected as invalid | Confirm the file is a real PDF and is within the configured size limit. |
| PDF indexes with no text | It may be scanned/image-only; OCR is not implemented. |
| Model download fails | Check internet access, available disk space, and retry. |
| `429 Please wait` | The web app currently limits each user to six questions per minute. |
| Port 8000 is already in use | Start with `python -m rag_prototype serve --port 8001`. |
| Users are logged out after restarting | Set a persistent, non-default `SECRET_KEY` in `.env`; changing it invalidates existing sessions. |
| Answer is refused | The question may not be supported by the indexed text or the relevance/citation/grounding checks may reject it. |

## 12. Stop and deactivate

Stop the server with `Ctrl+C`. Then deactivate the virtual environment:

```bash
deactivate
```

## Privacy reminder

With the default hosted LLM setup, retrieved document passages are sent to the configured provider for generation and may also be sent for query rewriting and grounding checks. Do not upload confidential, personal, or regulated documents unless you have reviewed the provider's data handling terms and configured an appropriate deployment.
