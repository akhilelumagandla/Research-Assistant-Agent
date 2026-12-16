FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/srv \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /srv

# 1) Dependencies first: this layer is rebuilt only when pyproject.toml changes.
#    The one-liner reads the dependency lists from pyproject.toml, so they are never duplicated here.
COPY pyproject.toml .
RUN python -c "import tomllib; p = tomllib.load(open('pyproject.toml', 'rb'))['project']; extra = p['optional-dependencies']; print(*p['dependencies'], *extra['postgres'], *extra['frontend'], sep=chr(10))" > requirements.txt \
    && pip install -r requirements.txt

# 2) The code. Secrets are NOT copied (.dockerignore); they come from the environment at run time.
RUN useradd --create-home --uid 1000 appuser
COPY --chown=appuser:appuser app ./app
COPY --chown=appuser:appuser mcp_server ./mcp_server
COPY --chown=appuser:appuser frontend ./frontend
COPY --chown=appuser:appuser .streamlit ./.streamlit
RUN chown appuser:appuser /srv
USER appuser

EXPOSE 8000 8501

# The API by default; the compose file overrides this for the Streamlit frontend (same image).
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
