# Inference image: CPU only, ships ONE frozen bundle (artifacts/bundle/current).
FROM python:3.12-slim
WORKDIR /app
COPY service/requirements.txt service/requirements.txt
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r service/requirements.txt
COPY src/ src/
COPY service/ service/
COPY artifacts/bundle/current/ bundle/
ENV HEQ_BUNDLE=/app/bundle HEQ_DEVICE=cpu PYTHONPATH=/app/src
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000"]
