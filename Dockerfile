FROM python:3.10-slim

WORKDIR /usr/src/app

RUN pip install --default-timeout=120 --retries=5 --no-cache-dir "torch==2.6.0"
RUN pip install --default-timeout=120 --retries=5 --no-cache-dir mysql-connector-python fastapi[standard] transformers chromadb Pillow

COPY --chmod=755 *.py .

EXPOSE 8000

CMD ["fastapi", "run", "backend.py"]
