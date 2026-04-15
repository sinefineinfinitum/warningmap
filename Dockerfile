FROM python:3.10-slim

WORKDIR /app

RUN apt-get update
RUN apt-get install -y build-essential
RUN rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade --no-cache-dir -r requirements.txt

COPY . .

CMD ["python", "main.py"]