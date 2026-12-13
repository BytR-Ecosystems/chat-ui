FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir \
    fastapi==0.115.6 \
    uvicorn[standard]==0.32.1 \
    httpx==0.28.1 \
    python-multipart==0.0.20 \
    pypdf==5.1.0 \
    python-docx==1.1.2

COPY app/ ./app/

ENV PYTHONUNBUFFERED=1

EXPOSE 8780

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8780"]
