FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=. \
    MLFLOW_DISABLE_AGENT_HINT=1

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY configs/ ./configs/
COPY src/ ./src/
COPY run_pipeline.sh .
COPY dvc.yaml .
COPY .dvc/ ./.dvc/

RUN chmod +x run_pipeline.sh

CMD ["./run_pipeline.sh"]
