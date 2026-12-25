# MaintiDoc : image unique (Streamlit + serveur MCP lancé en sous-processus stdio + Qdrant en mode fichier).
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/models
WORKDIR /app

# PyTorch version CPU : beaucoup plus légère que la version CUDA tirée par défaut (aucun GPU n'est utilisé).
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch \
 && grep -v -i "^pytest" requirements.txt > /tmp/req.txt && pip install -r /tmp/req.txt

COPY . .
# Utilisateur non-root ; data/ (index Qdrant, bases SQLite, journal d'audit) et /models (modèles) sont des volumes.
RUN useradd --create-home --uid 1000 maintidoc && mkdir -p /app/data /models && chown -R maintidoc /app /models
USER maintidoc

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4).status == 200 else 1)"
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false"]
