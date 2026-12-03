FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Override with loader,qdrant for a smaller image without local reranking.
ARG EXTRAS="loader,qdrant,rerank"

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[${EXTRAS}]" \
    && case ",${EXTRAS}," in *,rerank,*) python -c "from fastembed.rerank.cross_encoder import TextCrossEncoder" ;; esac \
    && useradd --create-home --uid 10001 appuser \
    && mkdir -p /var/lib/rag-gateway \
    && chown appuser:appuser /var/lib/rag-gateway

USER appuser
EXPOSE 8000
CMD ["uvicorn", "rag_gateway.main:app", "--host", "0.0.0.0", "--port", "8000"]
