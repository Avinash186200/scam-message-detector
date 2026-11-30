FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
# Core install only: the API serves the TF-IDF model by default and needs no model download.
RUN pip install --no-cache-dir . && useradd --create-home app
USER app
ENV SCAMDETECT_METHOD=tfidf
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')"
CMD ["uvicorn", "scamdetect.api:app", "--host", "0.0.0.0", "--port", "8000"]
