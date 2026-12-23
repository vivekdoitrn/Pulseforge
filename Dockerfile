FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt && python -m pip check
RUN useradd --create-home --uid 10001 pulseforge
COPY .streamlit/ .streamlit/
COPY stage5/ stage5/
COPY stage6/ stage6/
COPY LICENSE README.md ./
USER pulseforge
RUN python -c "from stage6.dashboard.simulation import sample; assert sample('Steady cutting', 0)['state'] == 'Normal'"
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health',timeout=3).read()"]
CMD ["python", "-m", "streamlit", "run", "stage6/dashboard/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--server.fileWatcherType=none"]
