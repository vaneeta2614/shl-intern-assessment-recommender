FROM python:3.12-slim

WORKDIR /srv

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Playwright needs its browser binary + OS-level libraries installed
# separately from the pip package. --with-deps pulls in the apt packages
# Chromium needs (fonts, libnss, etc.) on top of the browser itself.
RUN playwright install --with-deps chromium

COPY app ./app
COPY data ./data
COPY scraper.py .

# CATALOG_PATH defaults to data/catalog.json inside retrieval.py; if it doesn't exist
# at build/deploy time the app falls back to data/catalog_seed.json automatically.
# Run the scraper at build time to bake in the full live catalog:
#   docker build --build-arg RUN_SCRAPE=1 ...
ARG RUN_SCRAPE=1
RUN if [ "$RUN_SCRAPE" = "1" ]; then python scraper.py; fi

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

