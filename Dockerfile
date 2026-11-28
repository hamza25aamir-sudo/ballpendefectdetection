# Multi-stage Docker build for the inference API.
# TODO(student): finish this Dockerfile. The skeleton below works but is
# not production-ready: missing non-root user, no healthcheck, fat image.

FROM python:3.10-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# System deps for Pillow / OpenCV-free torch
RUN apt-get update && apt-get install -y --no-install-recommends \
        libjpeg62-turbo \
        libpng16-16 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY src ./src
COPY configs ./configs
# artifacts/ is mounted at runtime so the image stays small

EXPOSE 8000

# TODO(student): add HEALTHCHECK and switch to a non-root user
CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
