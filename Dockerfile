FROM python:3.13-slim
WORKDIR /lab
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir scikit-learn==1.9.1 pytest==9.1.1
COPY . .
CMD ["python", "-m", "robustlab"]
