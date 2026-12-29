FROM python:3.13-slim

WORKDIR /app
# The CPU build of PyTorch is far smaller than the default one
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY scripts ./scripts
RUN useradd --create-home app && mkdir -p /app/data && chown app /app/data
USER app
ENV HF_HOME=/app/data/models
EXPOSE 8000
CMD ["uvicorn", "secure_search.api:app", "--host", "0.0.0.0", "--port", "8000"]
