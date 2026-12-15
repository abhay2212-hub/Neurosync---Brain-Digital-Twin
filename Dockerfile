# NeuroSync live backend (API + dashboard). Works on Render, Railway, Fly.io, Hugging Face Spaces (Docker).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    NEUROSYNC_RAW=/app/mne_data MPLBACKEND=Agg PORT=7860
WORKDIR /app

COPY requirements.txt .
# CPU-only PyTorch keeps the image small (~1 GB instead of ~5 GB with CUDA)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY . .
# pre-fetch the cortex template so the first request is fast
RUN python -c "from nilearn import datasets; datasets.fetch_surf_fsaverage('fsaverage5')" \
 && mkdir -p data_cache mne_data && chmod -R 777 /app

EXPOSE 7860
CMD ["sh", "-c", "uvicorn server.app:app --host 0.0.0.0 --port ${PORT}"]
