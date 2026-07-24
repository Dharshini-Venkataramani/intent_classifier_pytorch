FROM python:3.11-slim

WORKDIR /app

# Install CPU-only PyTorch separately (much smaller than the default GPU-enabled build)
RUN pip install --no-cache-dir torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu

# Install remaining dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code and model artifacts
COPY app.py model.py preprocess.py data.py ./
COPY best_model.pt vocab.json labels.json ./

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]