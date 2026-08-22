# Reproducible environment for the sepsis detection backend.
#
# Build from the *backend* directory (that is the build context):
#     cd backend
#     docker build -t sepsis-backend .
#
# Run the training demo:
#     docker run --rm -v "$PWD/artifacts:/app/artifacts" sepsis-backend demo
#
# Run the FastAPI server instead (needs a reachable MongoDB):
#     docker run --rm -p 8000:8000 \
#       -e MONGODB_URI=mongodb://host.docker.internal:27017 \
#       --entrypoint python sepsis-backend \
#       -m uvicorn api.main:app --host 0.0.0.0 --port 8000
FROM python:3.11-slim

# System deps: libgomp is required by XGBoost / LightGBM at runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first for better layer caching.
# requirements.txt     -> ML pipeline (numpy, pandas, sklearn, xgboost, lightgbm, shap)
# requirements-api.txt -> serving layer (fastapi, uvicorn, motor, pydantic)
COPY requirements.txt requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir -r requirements-api.txt

# Copy the backend source (src/, api/, configs/, main.py, conftest.py, ...).
COPY . .

# Non-interactive matplotlib backend for headless SHAP plotting.
ENV MPLBACKEND=Agg

# Default: run the end-to-end demo, writing artifacts to /app/artifacts.
ENTRYPOINT ["python", "main.py"]
CMD ["demo"]
