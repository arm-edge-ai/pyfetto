FROM python:3.12-slim-bookworm

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl bash \
    && rm -rf /var/lib/apt/lists/*

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Install Python dependencies
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --group dev

# Install trace_processor
RUN curl -Lo /usr/local/bin/trace_processor_shell \
    https://get.perfetto.dev/trace_processor && \
    chmod +x /usr/local/bin/trace_processor_shell
ENV TRACE_PROCESSOR_SHELL=/usr/local/bin/trace_processor_shell

# Copy source
COPY . .

CMD ["uv", "run", "pytest", "--tb=short"]
