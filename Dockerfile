# ── 第 1 层：基础镜像 ──
FROM python:3.10-slim-bookworm

ENV LANG=C.UTF-8

# ── 第 2 层：APT 源 + 编译工具 + SSL 修复 ──
# 1. 将默认源地址替换为阿里云镜像（兼容 Bookworm 的新旧配置文件）
RUN sed -i 's/deb.debian.org/mirrors.aliyun.com/g' /etc/apt/sources.list.d/debian.sources && \
    sed -i 's/security.debian.org/mirrors.aliyun.com/g' /etc/apt/sources.list.d/debian.sources && \
    echo "deb http://mirrors.aliyun.com/debian/ bookworm main non-free non-free-firmware" > /etc/apt/sources.list && \
    echo "deb http://mirrors.aliyun.com/debian-security/ bookworm-security main non-free non-free-firmware" >> /etc/apt/sources.list

# 安装编译依赖 + SSL 相关依赖（修复 CA 证书和 OpenSSL）
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ libgomp1 \
    ca-certificates \
    openssl \
    libssl-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── 第 3 层：Python 依赖（关键优化区）──
# 1. 先复制 requirements.txt
COPY requirements.txt .

# 2. 配置 pip 默认使用阿里云镜像源（简化后续命令，避免 HTTPS 问题）
RUN mkdir -p /root/.pip && \
    echo "[global]\nindex-url = https://mirrors.aliyun.com/pypi/simple/\n[install]\ntrusted-host = mirrors.aliyun.com" > /root/.pip/pip.conf

# 3. 安装 PyTorch CPU 版本（官方源，避免第三方源缺属性）
RUN pip install --no-cache-dir torch==2.4.1 \
    --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt \
    -i https://pypi.tuna.tsinghua.edu.cn/simple

RUN pip show sentence-transformers && python -c "import sentence_transformers; print('✅ OK')"
    
# ── 第 4 层：项目代码 ──
COPY . .

EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]