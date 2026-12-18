FROM python:3.11-slim

# không ghi .pyc, in log ngay (docker logs thấy tức thì)
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

# cài dependencies trước, copy code sau: sửa code không phải cài lại thư viện (tận dụng cache của Docker)
COPY requirements-serving.txt .
RUN pip install --no-cache-dir -r requirements-serving.txt

COPY api ./api
COPY src ./src
COPY web ./web
COPY artifacts/model ./artifacts/model

# chạy bằng user thường, không phải root
RUN useradd -m appuser
USER appuser

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
