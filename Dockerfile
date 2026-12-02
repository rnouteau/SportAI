FROM python:3.11-slim

WORKDIR /app

COPY requirements-api.txt .

RUN pip install -r requirements-api.txt --no-cache-dir
COPY api/ /app/api
COPY pipeline/ /app/pipeline
COPY utils/ /app/utils

ENV SPORTAI_OUTPUTS=/data

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
