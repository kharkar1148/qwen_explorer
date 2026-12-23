FROM python:3.13.2-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    QWEN_MODE=base \
    QWEN_PORT=8000

WORKDIR /app

COPY pyproject.toml poetry.lock README.md ./
COPY qwen_explorer ./qwen_explorer
RUN pip install --no-cache-dir .

COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh && mkdir -p /app/qwen

EXPOSE 8000
VOLUME ["/app/qwen"]
ENTRYPOINT ["docker-entrypoint.sh"]
