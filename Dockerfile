FROM python:3.11-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    YOLO_OFFLINE=true YOLO_CONFIG_DIR=/tmp/yolo MPLCONFIGDIR=/tmp/mpl \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ANALYSIS_SLOTS=1
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl fonts-noto-cjk libgl1 libglib2.0-0 libgomp1 libsndfile1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY golf-h5-mvp/requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 torchvision==0.24.1 \
    && pip install -r requirements.txt opencv-python==4.11.0.86 && pip check
COPY golf-h5-mvp/prepare_model.py .
RUN curl --fail --location --retry 3 https://raw.githubusercontent.com/mrh-rafi-18/golf-club-detection-yolov11/main/yolov11-golf-club-detection.pt -o /tmp/club.pt \
    && python prepare_model.py /tmp/club.pt && rm /tmp/club.pt
COPY golf-h5-mvp/*.py .
COPY golf-h5-mvp/templates/index.html templates/index.html
RUN useradd --create-home --uid 10001 swing && rm -rf /tmp/yolo /tmp/mpl
USER swing
RUN python -m unittest test_tracking && python -c "import app, yolo_club; from analyzer import font; font(28)"
EXPOSE 7860
CMD ["sh","-c","exec python -m uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860} --no-access-log --no-server-header --no-proxy-headers"]
