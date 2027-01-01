FROM python:3.12-slim AS wheels
COPY inference/requirements.txt /build/requirements.txt
RUN pip wheel --wheel-dir /wheels -r /build/requirements.txt

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 XDG_CACHE_HOME=/tmp/cache NUMBA_CACHE_DIR=/tmp/numba OPENBLAS_NUM_THREADS=1
RUN --mount=type=bind,from=wheels,source=/wheels,target=/wheels pip install --no-index --no-cache-dir /wheels/*.whl
WORKDIR /release
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=10s --start-period=90s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health',timeout=9)"
CMD ["python","-m","uvicorn","main:app","--host","0.0.0.0","--port","8000","--no-access-log"]
