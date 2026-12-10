FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/xai-matplotlib-cache \
    PORT=8000

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir 'torch>=2.7,<3' --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m pip install --no-cache-dir -e .
COPY dashboard ./dashboard
COPY examples ./examples
COPY scripts/load_saved_projects.py scripts/load_example_projects.py scripts/start_dashboard.sh ./scripts/
RUN mkdir -p artifacts/projects /tmp/xai-matplotlib-cache \
    && chown -R 10001:10001 /app/artifacts /tmp/xai-matplotlib-cache

USER 10001:10001
EXPOSE 8000
CMD ["sh", "scripts/start_dashboard.sh"]
