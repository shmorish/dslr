FROM mcr.microsoft.com/devcontainers/base:bookworm
# グラフに日本語を表示するためのフォント
RUN apt-get update && apt-get install -y --no-install-recommends fonts-ipafont-gothic && rm -rf /var/lib/apt/lists/*
# uv は CI（.github/workflows/ci.yml）と同じ版。Python は uv が .python-version に従って入れる
COPY --from=ghcr.io/astral-sh/uv:0.13.1 /uv /uvx /bin/
