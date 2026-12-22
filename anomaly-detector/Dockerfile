FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY detector.py .

COPY utils/ ./utils/

COPY releases/ ./releases/

RUN mkdir -p /app/data /app/models

EXPOSE 8002

CMD ["python", "detector.py"]
