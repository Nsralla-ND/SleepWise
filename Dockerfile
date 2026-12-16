FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY sleepwell sleepwell
COPY data data
COPY app.py .
COPY static static
COPY templates templates
RUN useradd -m -u 1000 student && mkdir artifacts reports && chown student artifacts reports
USER student
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
RUN python -m sleepwell.experiment
EXPOSE 7860
CMD ["waitress-serve", "--listen=0.0.0.0:7860", "app:app"]
