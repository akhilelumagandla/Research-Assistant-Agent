# Placeholder: becomes the real API image on Day 13.
FROM python:3.12-slim
WORKDIR /srv
COPY pyproject.toml .
COPY app ./app
COPY mcp_server ./mcp_server
RUN pip install --no-cache-dir .
CMD ["python", "-m", "app.agent.graph"]
