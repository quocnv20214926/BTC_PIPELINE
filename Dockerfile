FROM python:3.12-slim
WORKDIR /app
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt
COPY pipeline pipeline
COPY sql sql
COPY assistant assistant
COPY model_training/modelv2.py model_training/modelv2.py
COPY model_training/strategy_h1.py model_training/strategy_h1.py
COPY model_training/nn_models.py model_training/nn_models.py
COPY model_training/bundle_io.py model_training/bundle_io.py
COPY model_training/positioning_data.py model_training/positioning_data.py
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
# Do not run as root. UID/GID match the first user on a Linux machine (the ./artifacts directory is mounted at /app/artifacts and
# must be writable: run `sudo chown -R 1000:1000 artifacts` once if the directory was created by root). Override with --build-arg APP_UID=...
ARG APP_UID=1000
ARG APP_GID=1000
RUN groupadd -g ${APP_GID} app && useradd -u ${APP_UID} -g ${APP_GID} -m app && mkdir -p /app/artifacts && chown -R app:app /app
USER app
CMD ["python", "-m", "pipeline", "status"]
