# One image for the server, the router and the demo. The first word after its name says which:
#   docker build -t flux-infer .
#   docker run -p 127.0.0.1:8000:8000 flux-infer flux.demo --host 0.0.0.0 \
#       --model Qwen/Qwen2.5-0.5B-Instruct --kv-gb 0.2
FROM python:3.13-slim

# PyTorch for CPUs. It is most of the image, and changes the least.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# The other dependencies come before the code, so that new code does not install them again.
WORKDIR /app
COPY pyproject.toml .
RUN mkdir -p src/flux && pip install --no-cache-dir -e ".[server]"
COPY src src

# Models are downloaded to /models, which can be a volume. It belongs to a user without any rights.
RUN useradd --create-home flux && mkdir /models && chown flux /models
ENV HF_HOME=/models PYTHONUNBUFFERED=1
USER flux
EXPOSE 8000

# The first start may have to download a model.
HEALTHCHECK --interval=5s --timeout=4s --retries=3 --start-period=15m \
    CMD ["python", "-c", "import urllib.request as r; r.urlopen('http://127.0.0.1:8000/health')"]
ENTRYPOINT ["python", "-m"]
CMD ["flux.server", "--help"]
