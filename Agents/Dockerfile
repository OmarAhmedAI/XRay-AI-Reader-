FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    API_HOST=0.0.0.0 \
    API_PORT=8000 \
    CHEST_XRAY_CHECKPOINT_PATH=/app/checkpoints/best_model.pt \
    CHROMA_PERSIST_DIR=/var/data/chroma_db \
    TORCH_DEVICE=cpu

# Install CPU-only PyTorch first to avoid ~2 GB of unused CUDA packages
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    "torch>=2.2.0" "torchvision>=0.17.0"

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-cache multilingual embedding model weights into the image
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')"

COPY . .

RUN mkdir -p /var/data/chroma_db

EXPOSE 8000

CMD ["python", "scripts/start_production.py"]
