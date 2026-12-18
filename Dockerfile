# MuJoCo ships manylinux wheels, so a slim base is enough - no system GL needed,
# because every figure is rendered head-less through matplotlib's Agg backend.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e .

COPY models ./models
COPY configs ./configs
COPY scripts ./scripts
COPY tests ./tests

# default: run the full experiment and leave the report in /app/results
CMD ["sysid", "run", "-c", "configs/default.yaml"]
