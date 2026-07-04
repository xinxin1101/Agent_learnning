# Agent Learning

一个用于学习 Agent Runtime、工具调用、状态持久化、审批流、FastAPI 服务化、PostgreSQL 迁移、JWT/Refresh Token 和 Redis 限流的 Python 项目。

## 本地启动

1. 安装 Python 依赖：

```powershell
python -m pip install -e ".[dev]"
```

2. 复制环境变量模板：

```powershell
Copy-Item .env.example .env
```

然后编辑 `.env`，填入真实的 `SILICONFLOW_API_KEY`、`JWT_SECRET_KEY` 和 `REFRESH_TOKEN_PEPPER`。

3. 启动 PostgreSQL 和 Redis：

```powershell
docker compose up -d postgres redis
```

4. 升级数据库：

```powershell
alembic upgrade head
```

5. 启动 FastAPI：

```powershell
python -m uvicorn agent_learning.api.app:app --host 127.0.0.1 --port 8000
```

前端测试页：

```text
http://127.0.0.1:8000/ui/
```

API 文档：

```text
http://127.0.0.1:8000/docs
```

## 测试

```powershell
python -m pytest -q
```

PostgreSQL 迁移验证：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\verify_migrations.ps1
```

## 注意

`.env`、运行快照、日志、缓存和本地 workspace 不应提交到 GitHub。仓库只保留源码、迁移脚本、测试和示例配置。
