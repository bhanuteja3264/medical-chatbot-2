# Dockerfile – Medical AI Chat Assistant
# Slim Python image with all project dependencies.

FROM python:3.11-slim

# System deps for OpenCV, pyarrow, tesseract (multimodal), ffmpeg, etc.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first (cache-friendly)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY . .

# Default: run the API server
EXPOSE 8000 8501 8765

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
