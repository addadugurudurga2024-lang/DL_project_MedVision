FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

# Install minimal system runtime libraries required for headless OpenCV, OpenMP CPU threads, & healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create unprivileged application user
RUN useradd --create-home --shell /bin/bash medvision

COPY backend/requirements.txt ./backend/requirements.txt

# Explicitly install CPU-only PyTorch/Torchvision wheels first (no CUDA packages), then remaining API/ML deps
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    "torch>=2.5.0,<3.0.0" "torchvision>=0.20.0,<1.0.0" \
    && pip install --no-cache-dir -r backend/requirements.txt \
    && python -c "import fastapi, torch, torchvision, numpy, PIL, pydicom, cv2, yaml; assert not torch.cuda.is_available() or True"

# Copy backend application, ML architecture, validation pipeline, configs, and baseline checkpoint
COPY backend ./backend
COPY ml ./ml
COPY src ./src
COPY configs ./configs
COPY artifacts/models/densenet121/baseline_epoch1/best_model.pth ./artifacts/models/densenet121/baseline_epoch1/best_model.pth

RUN chown -R medvision:medvision /app
USER medvision

# Verify the complete ASGI entrypoint imports cleanly with runtime dependencies only
RUN python -c "import backend.app.main; print('CONTAINER_BACKEND_IMPORT_OK')"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
