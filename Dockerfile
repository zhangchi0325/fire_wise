# ─────────────────────────────────────────────
# Dockerfile — FireWise 消防法规智能问答系统
# ─────────────────────────────────────────────
# 用法：
#   构建镜像：docker build -t firewise .
#   运行容器：见 docker-compose.yml 或 DOCKER_VOLUMES.md
#
# 国内加速要点：
#   ① Docker Desktop → Settings → Docker Engine → registry-mirrors 加 docker.1ms.run
#   ② APT 源 → 替换为中科大镜像（第 3 层）
#   ③ PyPI 源 → 替换为清华镜像（第 5 层）
# ─────────────────────────────────────────────

FROM python:3.10-slim

ENV LANG=C.UTF-8

# ── 第 3 层：国内 APT 源 + 编译工具 ──
# 把 Debian 的 APT 源换成中科大镜像，否则 apt-get 卡死
RUN sed -i "s@http://deb.debian.org@https://mirrors.ustc.edu.cn@g" /etc/apt/sources.list.d/debian.sources 2>/dev/null || true
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── 第 4 层：requirements.txt（利用缓存） ──
COPY requirements.txt .

# ── 第 5 层：国内 PyPI 源装依赖 ──
RUN pip install --no-cache-dir \
    -i https://pypi.tuna.tsinghua.edu.cn/simple \
    -r requirements.txt

# ── 第 6 层：项目代码 ──
COPY . .

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
