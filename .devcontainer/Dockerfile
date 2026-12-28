FROM mcr.microsoft.com/devcontainers/base:bookworm
# uv は CI（.github/workflows/ci.yml）と同じ版。Python は uv が .python-version に従って入れる
COPY --from=ghcr.io/astral-sh/uv:0.13.1 /uv /uvx /bin/
