    FROM python:3.10-slim

    WORKDIR /app
    
    RUN apt-get update && apt-get install -y git && rm -rf /var/lib/apt/lists/*
    
    COPY requirements.txt .
    RUN pip install --upgrade pip
    RUN pip install -r requirements.txt
    
    RUN python -c "from transformers import pipeline; pipeline('image-classification', model='trpakov/vit-face-expression')"
    
    COPY app.py .
    
    EXPOSE 7860
    
    ENV TRANSFORMERS_CACHE=/root/.cache/huggingface
    
    CMD ["python", "app.py"]
    