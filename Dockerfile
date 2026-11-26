# One image, two services (API + Streamlit). docker-compose.yml picks the command.
FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY api ./api
COPY app ./app
COPY .streamlit ./.streamlit

# models/ and data/ are NOT baked in: docker-compose mounts them as volumes, so you can
# retrain and the running containers pick up the new model without a rebuild.
EXPOSE 8000 8501
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
