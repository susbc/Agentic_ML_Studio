# =============================================================================
# Machine Learning Project - Dockerfile
# 多阶段构建，优化镜像大小
# =============================================================================

# -----------------------------------------------------------------------------
# 阶段 1: 构建阶段 - 安装依赖
# -----------------------------------------------------------------------------
FROM python:3.12-slim AS builder

# 设置工作目录
WORKDIR /app

# 设置环境变量
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# 安装系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# 复制依赖文件
COPY requirements.txt .

# 创建虚拟环境并安装依赖
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
# Use CPU wheels on both architectures to avoid bundling CUDA libraries.
RUN pip install --upgrade pip && \
    pip install --no-deps --index-url https://download.pytorch.org/whl/cpu 'torch==2.14.1+cpu' && \
    sed 's/^xgboost==/xgboost-cpu==/' requirements.txt > /tmp/runtime.txt && \
    pip install --no-compile -r /tmp/runtime.txt 'torch==2.14.1+cpu' && pip check

# -----------------------------------------------------------------------------
# 阶段 2: 运行阶段 - 最小化镜像
# -----------------------------------------------------------------------------
FROM python:3.12-slim AS runtime

# 设置工作目录
WORKDIR /app

# 设置环境变量
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_HEADLESS=true

# LightGBM needs the OpenMP runtime in the final image.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

# 从构建阶段复制虚拟环境
COPY --from=builder /opt/venv /opt/venv

# 创建非 root 用户
RUN useradd --create-home --shell /bin/bash appuser

# 复制项目文件
COPY --chown=appuser:appuser . .

# 创建必要的目录
RUN mkdir -p /app/input_data /app/output /app/model_code/saved /app/logs && \
    chown -R appuser:appuser /app

# 切换到非 root 用户
USER appuser

# 暴露端口
EXPOSE 8501

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

# 启动命令
CMD ["streamlit", "run", "web_app/app.py"]
