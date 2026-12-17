FROM python:3.11-slim

WORKDIR /app

# Install CPU-only PyTorch first to keep image size small on free tiers
RUN pip install --no-cache-dir torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY backend/ ./backend/
COPY frontend/ ./frontend/
COPY models/ ./models/

# Hugging Face Spaces uses port 7860; Render/Koyeb inject $PORT
ENV PORT=7860
EXPOSE 7860

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
