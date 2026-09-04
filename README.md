# AI 客服系统 · ch01 纯对话

## 启动

```bash
cp .env.example .env   # 填入真实 key(若已配置 .env 则跳过)
uv sync
uv run uvicorn app.main:app --reload --port 8000
```

## 验收 1:SSE 流式(逐 token)

```bash
curl -N -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"你好,你们退货政策是什么?"}'
```

预期:逐条滚出 `data: {"type":"meta"...}` → 多条 `data: {"type":"delta"...}` → `data: {"type":"done"}`

## 验收 2:两轮上下文

```bash
# 第一轮
curl -N -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"帮我看看订单 2025081200341 到哪了"}'
# 复制输出 meta 里的 conversation_id,第二轮带上:
curl -N -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"conversation_id":"<粘贴>","message":"上面那个单子几天能到?"}'
```

预期:第二轮回复与「订单 2025081200341」相关(接住上下文)。

## 验收 3:结构化提取

```bash
curl -X POST http://localhost:8000/api/extract \
  -H "Content-Type: application/json" \
  -d '{"text":"我那个订单2025090100777的衣服买大了,想换个小的"}'
```

预期:`{"order_id":"2025090100777","issue_type":"换货","expected_solution":"换小一码"}` 形态的 JSON。

## 提取评估

```bash
uv run python evals/run_extract_eval.py
```

## Windows Git Bash 注意

Git Bash 自带的 curl(mingw64)会对内联中文 body 做 argv 编码转换,导致 400 body parse error。
三种解决办法任选:
1. 把 body 写进文件再发:`curl -sN -X POST http://localhost:8000/api/chat -H "Content-Type: application/json" --data-binary @body.json`
2. 用 PowerShell / cmd 的 curl.exe
3. 在 Linux / macOS 上原样执行即可
