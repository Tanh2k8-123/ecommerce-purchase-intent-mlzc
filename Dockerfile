FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.19 /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PORT=7860

# Required runtime libgomp for LightGBM / XGBoost on Debian slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Non-root user created BEFORE uv sync (no chown layer duplication, HF Spaces & K8s compliant)
RUN useradd -m -u 1000 user && mkdir -p /app && chown user:user /app

USER user
WORKDIR /app

COPY --chown=user:user pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project --no-cache

COPY --chown=user:user features.py predict.py ./
COPY --chown=user:user models ./models

ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 7860

CMD ["sh", "-c", "uvicorn predict:app --host 0.0.0.0 --port ${PORT:-7860}"]

