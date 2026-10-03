# 开发启动入口:make dev = 起依赖容器(MySQL/Milvus/etcd/minio)+ 应用(127.0.0.1:8000)
# 说明:8001 落 Windows 保留端口段(winerror 10013),固定用 8000

.PHONY: dev

dev:
	docker compose up -d
	uv run uvicorn app.main:app --host 127.0.0.1 --port 8000

.PHONY: test

test:
	uv run pytest -q

.PHONY: eval-rag

eval-rag:
	uv run python evals/run_rag_eval.py
