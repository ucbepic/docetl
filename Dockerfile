# Build stage for Python dependencies
FROM python:3.11-slim AS python-builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
ENV DOCETL_HOME_DIR="/docetl-data"

WORKDIR /app

# Install third-party runtime dependencies + extras first so source edits reuse
# this layer. Use CPU-only PyTorch wheels by default (python:3.11-slim has no
# CUDA runtime), avoiding ~3.7 GB of NVIDIA CUDA 12 wheels (~7 GB unpacked).
# Pass --build-arg TORCH_INDEX_URL="" to install CUDA PyTorch from uv.lock.
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
COPY pyproject.toml uv.lock ./
RUN uv venv && \
    if [ -n "$TORCH_INDEX_URL" ]; then \
      uv export --frozen --no-dev --all-extras --no-emit-project --no-hashes --no-annotate --quiet > /tmp/req.txt && \
      grep -Ev '^(nvidia-|triton==|torch==|torchvision==)' /tmp/req.txt > /tmp/req-rest.txt && \
      grep -E '^(torch|torchvision)==' /tmp/req.txt > /tmp/req-torch.txt && \
      uv pip install --python .venv/bin/python --no-deps -r /tmp/req-rest.txt && \
      uv pip install --python .venv/bin/python --no-deps --index-url "$TORCH_INDEX_URL" -r /tmp/req-torch.txt && \
      rm -f /tmp/req*.txt; \
    else \
      uv sync --frozen --no-install-project --no-dev --all-extras; \
    fi

COPY docetl/ ./docetl/
COPY server/ ./server/
RUN touch README.md && \
    uv pip install --python .venv/bin/python --no-deps -e .

# Build stage for Node.js dependencies
FROM node:20-alpine AS node-builder

WORKDIR /app/website

# Update DOCETL_HOME_DIR to match final location
ENV DOCETL_HOME_DIR="/docetl-data"

COPY website/package*.json ./
RUN npm ci
COPY website/ ./
RUN npm run build

# Final runtime stage
FROM python:3.11-slim AS runtime

# Install Node.js
RUN apt-get update && apt-get install -y \
    curl \
    libgl1 \
    libglib2.0-0 \
    && curl -fsSL https://deb.nodesource.com/setup_20.x | bash - \
    && apt-get install -y nodejs \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy Python virtual environment from builder
ENV VIRTUAL_ENV=/app/.venv \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH="/app" \
    DOCETL_HOME_DIR="/docetl-data"

COPY --from=python-builder /app/.venv ${VIRTUAL_ENV}

# Copy Python application files
COPY docetl/ ./docetl/
COPY server/ ./server/
COPY tests/ ./tests/
COPY pyproject.toml ./
COPY .env ./

# Copy Node.js dependencies and application files
COPY --from=node-builder /app/website ./website

ENV PORT=3000

# Create data directory with appropriate permissions
RUN mkdir -p /docetl-data && chown -R nobody:nogroup /docetl-data && chmod 777 /docetl-data

# Define volume AFTER creating and setting permissions
VOLUME ["/docetl-data"]

# Expose ports for frontend and backend
EXPOSE 3000 8000

# Start both servers
CMD ["sh", "-c", "python3 server/app/main.py & cd website && npm run start"]
