FROM mambaorg/micromamba:1.5.8

COPY environment.yml /tmp/environment.yml
RUN micromamba create -y -n solar-pv-sota -f /tmp/environment.yml && \
    micromamba clean --all --yes

SHELL ["micromamba", "run", "-n", "solar-pv-sota", "/bin/bash", "-lc"]

WORKDIR /app
COPY . /app
RUN pip install -e .

CMD ["python", "scripts/train.py", "--model", "lgbm"]

# --- Runtime (optional service) ---
# To run the FastAPI demo service:
#   docker build -t pv-forecast .
#   docker run -p 8000:8000 pv-forecast uvicorn serve.app:app --host 0.0.0.0 --port 8000

# CUDA/Torch note:
# - For GPU builds, prefer a CUDA-enabled base image and install PyTorch per CUDA version.
# - Example (pseudo):
#   ARG TORCH_CHANNEL=cuda
#   # pip install torch==<ver> --index-url https://download.pytorch.org/whl/cu121
