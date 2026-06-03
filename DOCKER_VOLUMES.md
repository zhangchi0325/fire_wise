# Docker 数据卷挂载指南

## 哪些需要持久化

```
项目目录
├── chroma_db/       ← ⭐ 必需持久化   456 MB  向量库（最核心数据）
├── hf_cache/        ← ⭐ 必需持久化   4.3 GB   bge-m3 模型（构建太慢）
├── .env             ← ⭐ 必需注入               API Key 等配置
├── 消防法律及技术文档大全/  ← ○ 按需     716 MB   源文件（重摄入才需要）
├── 消防队案件信息/         ← ○ 按需     112 MB   源文件
└── 其他代码文件           ← ✗ 打镜像               COPY 进镜像即可
```

---

## 三种挂载方式

### 方式一：docker run（最直接）

```bash
docker run -p 8501:8501 \
  -v E:/FireWise/chroma_db:/app/chroma_db \
  -v E:/FireWise/hf_cache:/app/hf_cache \
  -v E:/FireWise/.env:/app/.env \
  firewise
```

### 方式二：docker-compose（推荐）

```yaml
# docker-compose.yml
version: '3.8'

services:
  firewise:
    build: .
    ports:
      - "8501:8501"
    volumes:
      # ⭐ 必需：向量库（不挂则每次启动空库，回答不了问题）
      - ./chroma_db:/app/chroma_db
      # ⭐ 必需：模型缓存（不挂则每次启动重新下载 bge-m3，4.3GB）
      - ./hf_cache:/app/hf_cache
      # ⭐ 必需：API Key 配置
      - ./.env:/app/.env
      # ○ 按需：源文档目录（如需在容器里重新 ingest）
      # - ./消防法律及技术文档大全:/app/消防法律及技术文档大全
      # - ./消防队案件信息:/app/消防队案件信息
    environment:
      - DEEPSEEK_API_KEY=${DEEPSEEK_API_KEY}
      # - CUSTOM_API_URL=http://fire-reg-kb:8000/search  # 联调时用
```

### 方式三：命名卷（named volumes）

```yaml
volumes:
  chroma-data:
  hf-cache:

services:
  firewise:
    build: .
    ports:
      - "8501:8501"
    volumes:
      - chroma-data:/app/chroma_db
      - hf-cache:/app/hf_cache
      - ./.env:/app/.env
```

首次启动前需手动导入数据：

```bash
# 把本地数据拷进命名卷
docker run --rm -v chroma-data:/data -v E:/FireWise/chroma_db:/src alpine \
  cp -r /src/. /data/
```

**不推荐**：命名卷管理成本高，bind mount 最直接。

---

## 首次启动流程

```bash
# 1. 构建镜像
docker build -t firewise .

# 2. 确认本地有 chroma_db 和 hf_cache
ls -la chroma_db/
ls -la hf_cache/

# 3. 启动
docker compose up

# 4. 浏览器访问
http://localhost:8501
```

**启动后验证**：
- 侧栏显示 chunk 数（正常 ≈ 60,340）
- 提问能返回结果 + 来源引用
- 切换 RAG / Agent 模式正常

---

## 常见问题

| 现象 | 原因 | 解决 |
|------|------|------|
| 侧栏显示 "0 chunks" | chroma_db 没挂上 | 检查 `-v chroma_db` 路径是否正确 |
| 启动慢（>30秒） | hf_cache 没挂，在下载模型 | 确认 `-v hf_cache` 生效 |
| 回答 "未检索到相关信息" | 向量库为空或路径不对 | 确认 chroma_db/chroma.sqlite3 存在 |
| API Key 错误 | .env 没注入 | 检查 `.env` 文件和 `env_file` 配置 |
| 容器内乱码 | 中文编码问题 | Dockerfile 加 `ENV LANG=zh_CN.UTF-8` |

---

## FireReg-KB 作为数据卷挂载到 FireWise（可选）

如果两个项目都容器化，FireWise 需要访问 FireReg-KB 的 chunks.json：

```yaml
# FireWise 的 docker-compose.yml
services:
  firewise:
    volumes:
      - ../FireReg-KB/output:/fire-reg-kb/output  # 只读挂载
    environment:
      - CUSTOM_CHUNKS_FILE=/fire-reg-kb/output/index/chunks.json
      - CUSTOM_API_URL=http://fire-reg-kb:8000/search

  fire-reg-kb:
    build: ../FireReg-KB
    ports:
      - "8000:8000"
    volumes:
      - ../FireReg-KB/output:/app/output
```

---

## 多环境策略

```bash
# 生产（带 GPU）
docker run --gpus all -p 8501:8501 \
  -v chroma_db:/app/chroma_db \
  -v hf_cache:/app/hf_cache \
  -v .env:/app/.env \
  firewise

# 开发（CPU，小批量测试）
docker run -p 8501:8501 \
  -v .:/app \
  -v chroma_db:/app/chroma_db \
  firewise
```

---

## 双容器部署（服务器场景）

服务器目录结构建议：

```
server/
├── FireWise/             # 问答系统
│   ├── Dockerfile
│   ├── docker-compose.yml  ← 主控文件
│   ├── chroma_db/
│   └── hf_cache/
│
└── FireReg-KB/           # 检索服务
    ├── Dockerfile
    ├── output/index/       ← 索引数据
    └── ...
```

### 启动双容器

```bash
# 在 FireWise 目录下执行
docker compose up -d
```

`docker-compose.yml` 已经配置了：
- `depends_on`：等 FireReg-KB 先启动，FireWise 才启动
- `CUSTOM_API_URL=http://fire-reg-kb:8000/search`：通过 Docker 内部网络通信，不走公网

### 验证联调

```bash
# 1. 检查两个容器都在跑
docker compose ps

# 2. 直接测试检索 API
curl "http://localhost:8000/search?q=消防水泵&k=3"

# 3. 打开 FireWise UI，侧栏切换到"自建知识库"
#    提问，看是否从 FireReg-KB 返回结果
http://localhost:8501
```

### 排错

| 症状 | 检查 |
|------|------|
| FireWise 提示"自建知识库连接失败" | `curl http://localhost:8000/health` 能否返回 |
| FireReg-KB 启动报错 "No such file" | `output/index/` 是否挂载成功，`docker compose logs fire-reg-kb` |
| 两个容器互相找不到 | 确认它们在同一 `docker-compose.yml` 的同一个网络 |
