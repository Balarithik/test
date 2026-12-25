FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple "torch>=2.16.0"
RUN pip install --no-cache-dir "transformers>=5.27.1" "django>=6.1.4" "gunicorn>=23.0"

COPY . ./

WORKDIR /app/llmtest

EXPOSE 10000

CMD ["sh", "-c", "python manage.py migrate --noinput && gunicorn llmtest.wsgi:application --bind 0.0.0.0:${PORT:-10000} --timeout 90"]
