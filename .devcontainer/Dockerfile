FROM mcr.microsoft.com/devcontainers/base:bookworm
# Japanese labels in the plots
RUN apt-get update && apt-get install -y --no-install-recommends fonts-ipafont-gothic && rm -rf /var/lib/apt/lists/*
# same uv as CI (.github/workflows/ci.yml); Python comes from .python-version via uv
COPY --from=ghcr.io/astral-sh/uv:0.13.1 /uv /uvx /bin/
