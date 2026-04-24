# LexiScan Auto — Dockerfile
# Week 4: Containerizes the entire NLP + OCR service
# Build:  docker build -t lexiscan-auto .
# Run:    docker run -p 5001:5001 lexiscan-auto

FROM python:3.11-slim

# Install system dependencies for Tesseract OCR and pdf2image
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    poppler-utils \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download spaCy base model
RUN python -m spacy download en_core_web_sm

# Copy application source
COPY src/ ./src/
COPY models/ ./models/

# Expose API port
EXPOSE 5001

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s \
    CMD curl -f http://localhost:5001/health || exit 1

# Run the Flask API
CMD ["python", "src/api/app.py"]
