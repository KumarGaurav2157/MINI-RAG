# Use official Python image
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy all backend files
COPY backend/ ./backend/
COPY frontend/ ./frontend/

# Create documents directory
RUN mkdir -p backend/data/documents

# Copy documents into the image
COPY backend/data/documents/ ./backend/data/documents/

# Pre-build the FAISS index at build time
WORKDIR /app/backend
RUN python rag_pipeline.py --build || echo "No documents yet — index will be built at runtime"

# Go back to app root
WORKDIR /app

# Expose port 7860 (Hugging Face default)
EXPOSE 7860

# Start the FastAPI server
CMD ["uvicorn", "backend.api:app", "--host", "0.0.0.0", "--port", "7860"]