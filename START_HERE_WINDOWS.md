# Timely Health / Iryax — run locally on Windows

This is a **local development/demo package** made from the existing chatbot project, with the previously tested Phase 1 retrieval fixes integrated. It includes the repaired 476-record ChromaDB index; no scraping or database rebuild is needed for the first launch.

## What you need

- Windows 10/11 with Python 3.10 or newer available as `python` in PowerShell.
- [Ollama for Windows](https://ollama.com/download/windows). The locally downloaded models are free to use; model inference speed depends on your computer.
- Internet access for the first installation of Python packages and Ollama models.

## First installation

1. Extract the ZIP, **keeping the `timelyhealth_bot` folder structure**.
2. Open the `timelyhealth_bot` folder in VS Code.
3. Open VS Code Terminal → PowerShell. Your prompt should end in `timelyhealth_bot>`.
4. Run the following in that folder:

   ```powershell
   .\install.bat
   ```

   This installs Python dependencies into the project's own `.venv`, installs the browser helper used for optional website synchronization, and creates `.env` from `.env.example` if missing.

5. Make sure Ollama is installed and available. In a new PowerShell terminal run:

   ```powershell
   ollama pull llama3.2:3b
   ollama pull nomic-embed-text
   ollama list
   ```

   The downloads may take time. If Ollama is not responding, launch the Ollama desktop app or run `ollama serve` in another terminal.

## Start the chatbot

In the project directory run:

```powershell
.\start.bat
```

Open **http://127.0.0.1:8000** in your browser. Health checks are at `/health` and `/ready` on the same local server. Press **Ctrl+C** to stop it.

Alternatively:

```powershell
.\.venv\Scripts\python.exe -m app
```

## Configuration provided by this package

The included `.env.example` sets:

```dotenv
CHROMA_DB_PATH=./data/chroma_db_repaired
WEBSITE_SYNC_ENABLED=0
WEBSITE_DEEP_SYNC_ENABLED=0
OLLAMA_LLM_MODEL=llama3.2:3b
OLLAMA_EMBED_MODEL=nomic-embed-text
```

The website's configured URLs are in `data/website_pages.json`. Auto-sync is **disabled** to protect the bundled index. If you later need live syncing, first create a backup and test the process on a disposable copy of the database. Do not enable it just to launch the chatbot.

**Important:** If you already have an `.env` from another project, the installer will not overwrite it. In that case, check that it points at `./data/chroma_db_repaired` and that both sync flags are `0`.

## Check the code

The tests below are regression tests, not a guarantee of answer correctness. Stop the application before running tests. Run from a new PowerShell terminal inside the project folder:

```powershell
$env:WEBSITE_SYNC_ENABLED = '0'
$env:WEBSITE_DEEP_SYNC_ENABLED = '0'
$tempDatabase = Join-Path $env:TEMP ('timelyhealth_test_' + [guid]::NewGuid().ToString('N'))
Copy-Item '.\data\chroma_db_repaired' -Destination $tempDatabase -Recurse
$env:CHROMA_DB_PATH = $tempDatabase
.\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_*.py' -v
```

When done, close that terminal so the temporary database environment variable does not affect normal startup. The test DB copy remains in your Windows Temp folder and can be removed later if you choose.

For browser streaming tests, if Node.js is installed:

```powershell
node --test tests/frontend_stream.test.cjs
```

## Questions to try in the widget

- What is Timely Health?
- List all products.
- What is Recruitment? What are its features?
- What is Payroll? Explain its benefits.
- List all services.
- Tell me more about the second product.
- Compare Recruitment and Payroll.
- What is Medical Camps?

If a reply is incorrect, check whether `/ready` succeeds and record the exact question, answer, cited URL, and response time. A passing unit test does **not** prove the live Llama model will answer every query correctly.

## Package scope and privacy

Included: application source, frontend, requirements, scripts, tests, website URL configuration, and the repaired ChromaDB index. Not included: your private `.env`, Git history, old databases or backups, virtual environments, temporary caches, or downloaded Ollama model weights.

This is not independently verified as production-ready. Keep it on `127.0.0.1` for local testing until you review answer correctness, medical safety, and the deployment configuration.
