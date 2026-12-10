FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    fonts-montserrat \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
COPY server/requirements-server.txt ./server/
RUN pip install --no-cache-dir -r requirements.txt -r server/requirements-server.txt \
    && pip uninstall -y opencv-python \
    && pip install --no-cache-dir --force-reinstall "opencv-python-headless>=4.10.0,<5.0.0"

COPY SKILL.md README.md ./
COPY scripts/ ./scripts/
COPY server/ ./server/

ENV PORT=8000
ENV SERVER_DATA_DIR=/app/server_sessions
ENV DISABLE_WHISPER=1
EXPOSE 8000

CMD uvicorn server.app:app --host 0.0.0.0 --port ${PORT:-8000}
