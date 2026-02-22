FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN python src/mission_ai/train.py
EXPOSE 8110
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8110"]
