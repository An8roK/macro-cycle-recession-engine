# Single shared container image for both:
#   - Cloud Run Service (default CMD): Streamlit dashboard on $PORT
#   - Cloud Run Job (override command): python scripts/publish_signals.py (v2) or python -m src.pipeline (v1)
FROM python:3.14-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8080

WORKDIR /app

# Install Python dependencies first to maximize Docker layer caching.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy runtime application code and declarative region registry.
COPY main.py app.py ./
COPY config ./config
COPY core ./core
COPY src ./src
COPY scripts ./scripts

EXPOSE 8080

# Use exec so SIGTERM from Cloud Run terminates Streamlit cleanly.
CMD ["sh", "-c", "exec streamlit run main.py --server.port=${PORT:-8080} --server.address=0.0.0.0 --server.headless=true --browser.gatherUsageStats=false"]
