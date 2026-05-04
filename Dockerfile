FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the model so it's cached in the image
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Copy app files
COPY . .

# Hugging Face Spaces runs on port 7860
EXPOSE 7860

CMD ["gunicorn", "chatbot:app", "--bind", "0.0.0.0:7860", "--timeout", "120"]
