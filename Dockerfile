FROM python:3.11-slim

# System deps: redis-cli for local dev, tini for proper PID-1 signal
# forwarding and zombie reaping inside the container.
RUN apt-get update && apt-get install -y --no-install-recommends \
        redis-tools \
        tini \
    && rm -rf /var/lib/apt/lists/*

# HF Spaces expects a non-root user for Docker Spaces.
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    GRADIO_SERVER_PORT=7860

WORKDIR /app
COPY --chown=user:user requirements.txt .
RUN pip install --user --no-cache-dir -r requirements.txt

COPY --chown=user:user . .

EXPOSE 7860
ENTRYPOINT ["tini", "--"]
CMD ["python", "app.py"]
