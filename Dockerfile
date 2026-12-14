FROM python:3.13-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN addgroup --system --gid 10001 appgroup \
    && adduser --system --uid 10001 --gid 10001 --no-create-home appuser

COPY pyproject.toml ./
COPY src ./src

RUN pip install --no-cache-dir .

COPY --chown=appuser:appgroup static ./static
RUN chown -R appuser:appgroup /app

USER appuser

EXPOSE 8787

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8787/api/health', timeout=3)" || exit 1

CMD ["uvicorn", "llm.app:app", "--host", "0.0.0.0", "--port", "8787"]
