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

# Install trace_processor
RUN curl -Lo /usr/local/bin/trace_processor_shell \
    https://get.perfetto.dev/trace_processor && \
    chmod +x /usr/local/bin/trace_processor_shell
ENV TRACE_PROCESSOR_SHELL=/usr/local/bin/trace_processor_shell

# Copy source
COPY . .
RUN uv sync --locked --group dev

CMD ["uv", "run", "--locked", "pytest", "--tb=short"]
