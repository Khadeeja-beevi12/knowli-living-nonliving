FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

COPY requirements.txt .
# CPU-only torch keeps the image smaller (sentence-transformers needs torch)
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt

COPY . .
# Train at build time so the model is baked into the image.
# Light version (no embeddings, lower accuracy):  RUN python train.py --backend tfidf
RUN python train.py

EXPOSE 8000
CMD ["sh", "-c", "uvicorn server:app --host 0.0.0.0 --port ${PORT:-8000}"]
