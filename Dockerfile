FROM python:3.10

WORKDIR /app

# Install dependencies first (cacheable layer).
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Optional but recommended for JavaScript-heavy pages during sync.
RUN PLAYWRIGHT_BROWSERS_PATH=/root/.cache/timelyhealth-playwright python -m playwright install chromium

COPY . .

EXPOSE 8000

CMD ["python", "-m", "app"]
