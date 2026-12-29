FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Keep the dependency layer cached when only the Python source changes.
# Look up the CPU wheel on PyTorch's torch page and other packages on PyPI.
COPY requirements.txt docker-constraints.txt ./
RUN python -m pip install --no-cache-dir \
        --find-links https://download.pytorch.org/whl/cpu/torch/ \
        --constraint docker-constraints.txt --requirement requirements.txt \
    && python -m pip check

# Docker initializes new output volumes from these writable directories.
RUN useradd --create-home --user-group model \
    && mkdir -p data/raw data/processed checkpoints \
    && chown model:model data/processed checkpoints

COPY src/ ./src/
USER model
CMD ["python", "src/main.py"]
