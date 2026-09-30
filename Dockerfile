FROM python:3.12-slim-bookworm

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl bash git \
    && rm -rf /var/lib/apt/lists/*

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Install Python dependencies
WORKDIR /app
ENV UV_PROJECT_ENVIRONMENT=/opt/pyfetto-venv
ENV PATH="/opt/pyfetto-venv/bin:$PATH"
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --group dev --no-install-project

# Match the processor used to generate the integration fixtures.
RUN set -eu; \
    processor_arch="$(dpkg --print-architecture)"; \
    case "$processor_arch" in \
        amd64) processor_platform=linux-amd64; \
            processor_sha256=411402424f34f2ac1fafa819493c13827ae5a10e335d9387a483c4b696b7f6e1 ;; \
        arm64) processor_platform=linux-arm64; \
            processor_sha256=e52888ab9b7d4f3d2620a6f803402e60a11230536d048d0ece4f33b78dd7c368 ;; \
        armhf) processor_platform=linux-arm; \
            processor_sha256=e45b30a268e2a68f528cb181414383a02317b0e9ab530edb72041faf9fa60468 ;; \
        *) echo "Unsupported Perfetto architecture: $processor_arch" >&2; exit 1 ;; \
    esac; \
    curl --fail --location --silent --show-error \
        --proto '=https' --proto-redir '=https' \
        --output /usr/local/bin/trace_processor_shell \
        "https://commondatastorage.googleapis.com/perfetto-luci-artifacts/v52.0/$processor_platform/trace_processor_shell"; \
    printf '%s  %s\n' "$processor_sha256" /usr/local/bin/trace_processor_shell \
        | sha256sum --check --strict; \
    chmod +x /usr/local/bin/trace_processor_shell
ENV TRACE_PROCESSOR_SHELL=/usr/local/bin/trace_processor_shell

# Copy source
COPY . .
RUN uv sync --locked --group dev

CMD ["uv", "run", "--locked", "pytest", "--tb=short"]
