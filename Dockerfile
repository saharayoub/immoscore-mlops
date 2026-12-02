FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34

WORKDIR /app

# Les dépendances avant le code : modifier src/ ne relance pas l'installation
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY params.yaml .

CMD ["sh", "-c", "python src/data_process.py && python src/split.py && python src/train.py && python src/eval.py"]
