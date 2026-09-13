# AI 客服系统 · ch02 Function Calling 工具链

> ch01 纯对话 + ch02 单轮工具调用:模型自己决定调什么工具(查订单/商品/物流、FAQ 检索、建人工工单),
> 聊天页气泡内显示工具轨迹徽章;会话与消息(含工具调用)全量落 MySQL(Docker)。

## 启动(ch02 起:先起库再起服务,否则 fail-fast 拒启)

```bash
cp .env.example .env   # 填入真实 key(若已配置 .env 则跳过)
uv sync
docker compose up -d   # MySQL 8.4 @ 宿主机 3307;首建自动执行 sql/ch02.sql(建表+faq 测试数据)
uv run uvicorn app.main:app --port 8000
```

浏览器打开 <http://localhost:8000> 即聊天页。注意:本机若设置了 `http_proxy`(哪怕代理已失效),
uvicorn 出站调模型 API 会 502 Connection error——启动前 `unset http_proxy https_proxy`
(或 `env -u http_proxy -u https_proxy uv run uvicorn ...`)。

## ch02 验收(浏览器或 curl)

浏览器:开场 chips 点「订单 1001 的物流到哪了」,观察气泡内工具徽章(`▶ query_logistics 执行中…` → `✔`)与流式回答。

curl(中文 body 建议走文件,见文末 Windows 注意):

```bash
printf '{"message":"订单 1001 的物流到哪了","user_id":"demo"}' > body.json
curl -sN --noproxy '*' -X POST localhost:8000/api/chat -H "Content-Type: application/json" --data-binary @body.json
```

预期帧序:`meta(conversation_id 为 DB 数字串)` → `tool(query_logistics) running` → `tool done ok:true` → 多条 `delta` → `done`,回答引用工具返回的物流数据。
换 `退货政策是什么` → `query_faq` 命中 FAQ 作答;
换 `邮费是多少` → `query_faq` 0 命中(**漏召回是预期结果**,模型按一般规则作答并声明仅供参考——留给 ch03 向量检索升级)。

## ch02 测试与评估

```bash
uv run pytest -q                                  # 全量(含真 MySQL 集成测试;库未起时集成用例自动 skip)
uv run pytest -m "not integration" -q             # 只跑单测
env -u http_proxy -u https_proxy uv run python evals/run_tool_eval.py   # 真模型 3 条标注问法,全过退出码 0
```

改过 `sql/ch02.sql` 后需 `docker compose down -v && docker compose up -d` 重建数据卷(initdb 只在首建执行)。

---

# ch01 纯对话(验收仍有效)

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
curl -sN -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  --data-binary @- <<'EOF'
{"message":"帮我看看订单 2025081200341 到哪了"}
EOF
# 复制输出 meta 里的 conversation_id,第二轮带上(强制回忆问法,确定性验证上下文注入):
curl -sN -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  --data-binary @- <<'EOF'
{"conversation_id":"<粘贴>","message":"我上一条消息里提到的订单号是多少?直接把数字打出来"}
EOF
```

预期:第二轮回复包含 `2025081200341` —— 该数字只可能来自服务端存储的第一轮历史。
(自然语言追问如「上面那个单子几天能到」也可用,但在 temperature 0.7 下属非确定性提问,不作为验收判据。)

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

另外:本机若设置了 `http_proxy` / `https_proxy`(哪怕代理已失效),curl 访问 localhost:8000 也会走代理而挂起。
执行前先 `unset http_proxy https_proxy`(或给每条 curl 加 `--noproxy '*'`)。
