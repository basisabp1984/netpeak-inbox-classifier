# Лёгкий образ: пайплайну не нужен компилятор — все зависимости идут колёсами.
FROM python:3.11-slim

# Кириллица в выводе не должна превращаться в мусор внутри контейнера.
ENV PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Зависимости отдельным слоем: правка кода не заставляет ставить их заново.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY prompts/ ./prompts/
COPY tests/ ./tests/
COPY input_requests.csv .

# Не root: у процесса нет причин иметь права на запись вне рабочей папки.
RUN useradd --create-home --uid 1000 app && chown -R app:app /app
USER app

# Ключ передаётся при запуске (--env-file .env), а не зашивается в образ.
ENTRYPOINT ["python", "-m", "src.main"]
