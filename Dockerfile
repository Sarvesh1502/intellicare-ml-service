FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
COPY requirements.txt .
# CPU-only PyTorch wheels (no CUDA) keep the image within Render's limits.
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
COPY app ./app
COPY training ./training
COPY artifacts ./artifacts
COPY configs ./configs
COPY docs ./docs
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser
ENV PORT=10000
EXPOSE 10000
CMD ["sh","-c","uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers"]
