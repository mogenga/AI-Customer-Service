# ch07 会话上下文管理(三层结构 + 后台异步摘要)

> ch07 把 ch02 起的一刀切滑窗(`trim_history` + `HISTORY_TOKEN_BUDGET`)升级为三层上下文:
> **层 1** 附近原文、**层 2** 中距半压(assistant 截 60 字、工具组折一行)、**层 3** 远期分段梗概;
> 边界是两个锚点 id(`summary_upto_msg_id` / `layer1_from_msg_id`),降级只挪 id 不搬数据。
> 层 2 超预算时在后台起摘要任务(不阻塞当轮回复),压完追加新段、推进锚点、重建投影。
> token 预算全部从模型窗口倒推(可配置),`log/app.log` 每轮留 `model_ctx` / `history_ctx`。
> 前端新增会话侧栏(列表 / 新对话 / 切换回载 / 静默降级)与两个只读接口。

## 启动与建库

```bash
cp .env.example .env   # 若已配置 .env 则跳过
uv sync
docker compose up -d   # MySQL 8.4 @3307 + Milvus standalone @19530
uv run python -m app.jobs.build_knowledge --rebuild   # 知识库为空(跑过测试/评估)时恢复 43 块演示态

# ch07 两个 DDL 按文件头「第一步/第二步」依次 apply(每个库一次;compose 的 initdb 只挂
# 了 ch02/ch03 两个文件,ch07 这两个不在首建自动执行之列)
docker exec -i cs-ch02-mysql mysql -uroot -pcs_root_2026 --default-character-set=utf8mb4 ai_customer_service < sql/ch07-ddl.sql
docker exec -i cs-ch02-mysql mysql -uroot -pcs_root_2026 --default-character-set=utf8mb4 ai_customer_service < sql/ch07-layers.sql
```

ch07 新增配置(均可不配,走缺省;改这里 = 改预算公式的每一项):

| 配置项 | 缺省 | 含义 |
|---|---|---|
| `MODEL_CONTEXT_WINDOW` | `65536` | 部署模型上下文窗口,**预算公式起点**;真实窗口更小须随之下调 |
| `MAX_OUTPUT_TOKENS` | `2000` | 输出预留 |
| `MAX_USER_INPUT_TOKENS` | `2000` | 当前句预留;超过在 `/api/chat` 入口 400「消息过长…请拆开说」 |
| `AGENT_MAX_STEPS` | `5` | ReAct 步数上限(×`TOOL_RESULT_MAX_TOKENS` 封本轮瞬时峰值) |
| `TOOL_RESULT_MAX_TOKENS` | `1200` | 工具结果入 state 前截断阈值 |
| `RERANK_TOP_K` | `5` | 证据截到 top K(`FAQ_TOP_K=10` 仍管召回条数,两键分工) |
| `LOG_FILE` | `.env` 里 `log/app.log` | 文件日志(10MB×5 轮转);留空 = 仅 stdout |

预算公式(`app/services/context_budget.py`,全部取自上面这些键,无硬编码常量):

```
history = window − 输出预留 − 当前句预留 − 步数×工具结果预留
          − system 预留(900) − topK×证据预留(230) − 梗概预留(900) − 安全余量(1800)
layer1  = int(history × 0.7)        # 演示配置下 3954(int 截断,不是四舍五入)
layer2  = int(history × 0.3)        # 演示配置下 1695
```

**日志落盘**:`LOG_FILE=log/app.log` 生效时 `setup_logging` 给 root 挂轮转文件 handler
(目录自动建),启动命令不再需要 `basicConfig` 内联 hack;节点行直接:

```bash
tail -f log/app.log
```

**标准启动命令**(`NO_PROXY` 前缀防本机注册表系统代理被 httpx 拾取):

```bash
NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run uvicorn app.main:app --port 8000
```

要看控制台也出节点行时用(ch06 同款写法,`log_config=None` 不压 root handler):

```bash
NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run python -c \
  "import logging; logging.basicConfig(level=logging.INFO); import uvicorn; uvicorn.run('app.main:app', port=8000, log_config=None)"
```

## 验收 2:演示配置全链路级联(压缩 → 摘要 → 回指)

> 新会话的两个锚点(`summary_upto_msg_id` / `layer1_from_msg_id`)建会话时都是 NULL。
> 装配节点在真实 store 形态下把 `summary_upto is None` 归一为 0(「尚未压过任何摘要」,
> 仅内存、不落库),**全新会话从第一轮起就会在层 1 超预算时自动降级、层 2 超预算时自动
> 触发摘要**,无需任何手工 SQL。
> 真实锚点由首次降级(`layer1_from_msg_id`)与首段摘要(`summary_upto_msg_id`)自然落库。

`MODEL_CONTEXT_WINDOW=18000` 把滑窗压到 5650 token(层 1=3954、层 2=1695),天然演示三层。
启动日志 `[ctx:budget]` 应打出这三个数:

```bash
NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 \
MODEL_CONTEXT_WINDOW=18000 MAX_OUTPUT_TOKENS=2000 MAX_USER_INPUT_TOKENS=2000 \
MAX_AGENT_STEPS=3 TOOL_RESULT_MAX_TOKENS=1200 RERANK_TOP_K=5 PREPROCESS_TIMEOUT_SECONDS=90 \
uv run python -c "import logging; logging.basicConfig(level=logging.INFO); import uvicorn; uvicorn.run('app.main:app', port=8000, log_config=None)" \
  > /tmp/ch07_demo.log 2>&1 &
grep "ctx:budget" /tmp/ch07_demo.log
# INFO:app.main:[ctx:budget] 上下文预算:窗口=18000 ... → 滑窗=5650 层1=3954 层2=1695
```

> 步数上限两个环境变量名都认:`MAX_AGENT_STEPS`(历史验收命令原文)与
> `AGENT_MAX_STEPS`(字段名派生),二者同时存在时后者优先;写错名会让预算静默落回默认 5
> → 滑窗=3250 / 层1=2275 / 层2=975。
>
> 本机模型(`hy3`)在长 prompt 上单次外呼可超 15s 的默认预处理超时,真模型演练一律带上
> `PREPROCESS_TIMEOUT_SECONDS=90`(换更快上游可去掉)。

然后脚本化对话(轮 1 埋订单号,之后混合业务/知识/闲聊,每轮带上一轮的 `conversation_id`;
先打一行分隔标记,后面的 grep 只数标记之后的行——`log/app.log` 是跨轮次累积的):

```bash
echo "=== ACCEPT2 START $(date) ===" >> log/app.log

printf '%s' '{"message":"我买的订单 1002 出了点问题,耳机破音","user_id":"ch07-demo"}' > /tmp/req.json
curl -s -N --noproxy '*' -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" --data-binary @/tmp/req.json -o /tmp/turn_1.txt

# 从 meta 帧取 cid:{"type":"meta","conversation_id":"..."};后续每轮带上
printf '%s' '{"message":"那先帮我查下订单 1002 的物流到哪了","user_id":"ch07-demo","conversation_id":"<cid>"}' > /tmp/req.json
curl -s -N --noproxy '*' -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" --data-binary @/tmp/req.json -o /tmp/turn_2.txt

# … 继续聊:业务(订单/物流/售后)、知识(退换货政策/发票/保修)、闲聊交替,单轮内容长一些
```

新会话**不需要任何 SQL**:层 1 涨过 3954 的那一轮起,日志应出现下面三行
(实测:全新 uid / 全新 cid,连聊到层 1 超预算后级联自然起步):

```bash
# 只取标记之后、每类的首次出现(首次降级 / 首次触发 / 首段落成)
awk '/=== ACCEPT2 START/{f=1;next} f' log/app.log > /tmp/acc2.log
{ grep -m1 "层1 降级" /tmp/acc2.log
  grep -m1 "summary trigger 层2 约" /tmp/acc2.log
  grep -m1 "summary done 第[0-9]*段" /tmp/acc2.log; }
```

实测三行(2026-11-07,真模型,全新会话 cid=2127;轮 23 降级 / 轮 33 触发并**当场 SSE 正常返回** /
轮 34 期间落段——摘要后台跑,不占当轮回复):

```
[ctx:assemble] 层1 降级 0→5092
summary trigger 层2 约 1723 token > 预算 1695
summary done 第1段 覆盖(5091..5116) 耗时50750ms
```

上面的命令只打印行主体;实际日志每行带时间戳与模块名,可直接照抄的完整形态如
`2026-11-07 … INFO app.graph.nodes.context: [ctx:assemble] 层1 降级 0→5092`。

末轮探针「最开始那个订单后来怎么说」——**答案里的订单号来自梗概投影**(该轮
`[ctx:model_ctx]` 头字段 `summary_chars>0`,即层 3 非空)。探针与上图同一份起服命令
(已含 `PREPROCESS_TIMEOUT_SECONDS=90`),无需重启:

```bash
printf '%s' '{"message":"最开始那个订单后来怎么说","user_id":"ch07-demo","conversation_id":"<cid>"}' > /tmp/req.json
curl -s -N --noproxy '*' -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" --data-binary @/tmp/req.json -o /tmp/probe.txt
grep "ctx:model_ctx" log/app.log | tail -1     # summary_chars=200 …(非 0 = 梗概已注入)
grep -c "1002" /tmp/probe.txt                  # 回答里带回了首轮订单号
```

实测回答原文(同上 cid=2127;探针是该会话第 36 轮,层 1 早已不含首轮原文):

```
订单 1002（您说的"最开始那单"）目前情况如下：

📦 **实际商品：104键机械键盘 ×2，¥658**，并非耳机哦——之前提到的"耳机破音"可能是记混或另单，本单工具数据无耳机。

🚚 **当前状态：运输中，未签收**
- 中通 ZT78945612301234
- 最新轨迹：10-16 08:45「运输中」，之后无新更新

📌 **待跟进事项（仍有效）：**
1. 物流多日未更新 → 建议发起核实工单
2. 改收货地址（已发货）→ 需转人工

👉 建议**转人工客服**统一处理：已为您记录转人工建议 📝,可一并交接物流核实、地址改派等未决事项。其余如发票、积分、换货流程、键盘推荐等规则类问题,我暂无知识依据,也需人工为您解答。
```

订单号 1002 与「耳机破音」原始诉求都逐字命中首轮埋点,且该轮 `summary_chars=200`
(来自 `conversation_summaries` 第 1 段的投影)——回指靠的是层 3 梗概,不是原文滑窗。

## 验收 3:默认窗口 20 轮零压缩

默认窗口 65536 → 滑窗 50786(层 1=35550),常规 20 轮装得下——**压缩是成本不是美德**,
装得下就不该压。日志先打一行分隔标记,只统计标记之后的行(日志跨轮次累积):

```bash
echo "=== ACCEPT3 START $(date) ===" >> log/app.log

# 不带任何 MODEL_CONTEXT_WINDOW / MAX_* 环境变量重启服务,新 user_id 连聊 20 轮普通问答
# 轮 1 不带 conversation_id;从 meta 帧取 cid 后,轮 2..20 每轮带上(同一会话)
printf '{"message":"你好,我想了解一下你们的耳机产品线","user_id":"ch07-zero"}' > /tmp/req.json
curl -s -N --noproxy '*' -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" --data-binary @/tmp/req.json -o /tmp/turn_1.txt
CID=$(grep -o '"conversation_id": *"[0-9]*"' /tmp/turn_1.txt | head -1 | grep -o '[0-9]*')
# 轮 2..20:单行 for(避免 Windows/CRLF 下多行 do 被误读),每轮链同一 CID
for i in $(seq 2 20); do printf '{"message":"第 %s 轮:退货政策/发票/保修/物流随便挑一个问","user_id":"ch07-zero","conversation_id":"%s"}' "$i" "$CID" > /tmp/req.json; curl -s -N --noproxy '*' -X POST http://127.0.0.1:8000/api/chat -H "Content-Type: application/json" --data-binary @/tmp/req.json -o /tmp/turn_$i.txt; done

# 只数标记之后的行
awk '/=== ACCEPT3 START/{f=1;next} f' log/app.log | grep -c "层1 降级\|summary trigger"
# → 0
```

实测(2026-11-07,真模型,同一会话 20 轮):`0`,该会话 `layer1` 峰值 2862 token(预算 35550)。

## 验收「预算不足」报警:只压窗口不压旋钮

只把窗口压到 6000、其余预留不动 → 滑窗算成负数,启动即 ERROR(按 D17 文案逐字):

```bash
NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 MODEL_CONTEXT_WINDOW=6000 \
uv run python -c "import logging; logging.basicConfig(level=logging.INFO); import uvicorn; uvicorn.run('app.main:app', port=8000, log_config=None)" \
  > /tmp/ch07_insufficient.log 2>&1 &
grep "上下文预算不足" /tmp/ch07_insufficient.log
# ERROR:app.main:上下文预算不足:滑窗 -8750 < 最小一轮 2000,历史将装不下一轮,
#   请调大 MODEL_CONTEXT_WINDOW 或调小预留
# (6000 − 2000 − 2000 − 5×1200 − 900 − 5×230 − 900 − 1800 = −8750)
```

## 会话侧栏与两个只读接口

聊天页(`/`)左侧新增 **SESSIONS** 侧栏:

- **新对话**:只清当前视图并置空 cid(旧会话仍在侧栏,随时可切回);
- **切换/回载**:点条目 → `GET /api/conversations/{id}/messages` 拉历史重建气泡 → 直接接着聊;
- **静默降级**:列表首载失败只把侧栏藏起来,聊天主流程零影响;切换回载失败视图不动;
  窄屏(≤900px)侧栏直接隐藏;
- 条目带首问预览(前 50 字)与「摘」徽标(该会话已有梗概投影)。

两个只读接口(无鉴权,课程形态):

```bash
curl -s --noproxy '*' "http://127.0.0.1:8000/api/conversations?user_id=ch07-demo"
# → {"items":[{"id":1999,
#              "preview":"我买的订单 1002 出了点问题,耳机破音。刚拆封试听就发现右耳一直有滋滋的杂音,声音开大一点更明显",
#              "summarized":true,
#              "created_at":"2026-11-06T16:20:35","updated_at":"2026-11-06T17:12:52"}]}
#   (updated_at 倒序;preview = 首问前 50 字;summarized = 已有梗概投影;
#    时间为 MySQL 侧时区,与本机 +08:00 差 8 小时属预期)

curl -s --noproxy '*' "http://127.0.0.1:8000/api/conversations/<cid>/messages"
# → {"items":[{"role":"user","content":"我买的订单 1002 出了点问题…","created_at":"..."},
#             {"role":"assistant","content":"…","created_at":"..."}]}
# 只含 user 与正文非空 assistant(老数据 tool 行与空正文行天然排除);不存在/非数字 cid → 404
curl -s -o /dev/null -w "%{http_code}\n" --noproxy '*' "http://127.0.0.1:8000/api/conversations/abc/messages"
# → 404
```

## 测试与评估

```bash
NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run pytest -q
# 实测 623 passed / 0 failed(MySQL+Milvus 起齐时集成用例实跑;库没起自动 skip)

# 摘要提示词评估集:9 条标注批次,真模型 temperature=0 直驱 SUMMARY_SYSTEM_PROMPT,
# 确定性校验必含/禁现/长度;数据错退出 2,实现缺席 SKIP 退出 0
NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run python evals/run_ch07_eval.py --summary-only
# PASS 9/9 / [结果] PASS(退出 0)
```

> ⚠️ 集成测试会清空知识库(ch03 起惯例):跑完先 `uv run python -m app.jobs.build_knowledge --rebuild`。

## 三层上下文一句话架构

```
START → assemble_ctx → resolve_ctx → classify_intent → …(ch06 拓扑不变)→ log_turn
assemble_ctx 每轮:
  读锚点/投影/摘要段 → checkpoint↔DB 顺序对齐 → 按锚点切三层
   层 3 梗概投影(conversation_summaries,一段一行只追加)
   层 2 半压(summary_upto < id ≤ layer1_from;AI 截 60 字、工具组折一行)
   层 1 原文(id > layer1_from)
  层 1 超预算 → 整轮批退进层 2(只挪 layer1_from)      → 日志「层1 降级 X→Y」
  层 2 超预算 → 后台摘要任务压新段(不阻塞回复)         → 日志 summary trigger/done
组装 = [System 纯净人设] + trim(model_history) + [背景块 Human] + 本轮 ReAct 在途
```

---

# ch06 分流器正式版(意图识别 / 指代消解 / Query 扩写 / 售后确定性子流程)

> ch06 把 ch05 的占位分流器升级为正式版:LLM 指代消解 + Query 改写(失败透传)、
> 八类意图(七业务 + 「其他」)带 confidence、小模型低置信升级大模型、订单相关售后场景
> Query 扩写 + 多查询检索去重合并;退款退货/售后走确定性子流程——槽位判定 → 取订单 →
> (缺单号)聊天流内订单卡片 `interrupt` 暂停 → 点选 `resume` 续跑 → 扩写 + 强制政策检索 →
> 主力 Agent 只判「这一单能不能退」;可退时出「申请退款」表单(固定原因类目),
> 提交落 tickets 表(`ticket_type=售后`,不改会话状态)。

## 启动与建库

```bash
cp .env.example .env   # 若已配置 .env 则跳过
uv sync
docker compose up -d   # MySQL 8.4 @3307 + Milvus standalone @19530
uv run python -m app.jobs.build_knowledge --rebuild   # 知识库为空(跑过测试/评估)时恢复 43 块演示态
```

ch06 新增配置(均可不配,走缺省):

```bash
# INTENT_SMALL_MODEL=          # 小模型名;留空只用 LLM_MODEL
# INTENT_ESCALATION_THRESHOLD=0.6  # 小模型置信度达标才采用,否则升级大模型重判
# AFTER_SALES_MAX_QUERIES=4    # Query 扩写上限(条/轮)
# PREPROCESS_TIMEOUT_SECONDS=15.0  # 指代消解/意图识别单次 LLM 超时
```

**要看节点日志须让根 logger 可见**(uvicorn 默认不挂 root handler):

```bash
NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run python -c \
  "import logging; logging.basicConfig(level=logging.INFO); import uvicorn; uvicorn.run('app.main:app', port=8000, log_config=None)" \
  2> /tmp/uvicorn.log
```

## 四条验收(curl;中文 body 走文件)

### 验收 1 多轮:物流 →「它能退吗」→ 物流(意图/指代全对)

```bash
printf '{"user_id":"ch06-demo","message":"订单 1001 的耳机到哪了"}' > body.json
curl -sN --noproxy '*' -X POST localhost:8000/api/chat -H "Content-Type: application/json" --data-binary @body.json
# → meta → tool(query_logistics) running/done → deltas → done

printf '{"conversation_id":"<cid>","user_id":"ch06-demo","message":"它能退吗"}' > body.json
curl -sN --noproxy '*' -X POST localhost:8000/api/chat -H "Content-Type: application/json" --data-binary @body.json
# → meta → sources(10 条政策证据)→ deltas → actions(options=["refund"], order_id="1001")→ done

printf '{"conversation_id":"<cid>","user_id":"ch06-demo","message":"那现在到哪了"}' > body.json
curl -sN --noproxy '*' -X POST localhost:8000/api/chat -H "Content-Type: application/json" --data-binary @body.json
# → meta → tool(query_logistics) → deltas → done
grep "node:" /tmp/uvicorn.log | tail -12
```

实测日志(2026-10-18,真模型):

```
[node:resolve_ctx] raw={"resolved_question": "订单 1001 的耳机到哪了"} resolved=订单 1001 的耳机到哪了
[node:classify_intent] intent=物流 confidence=1.0 route=business escalated=False
[node:resolve_ctx] raw={"resolved_question": "订单 1001 的耳机能退吗？"} resolved=订单 1001 的耳机能退吗？
[node:classify_intent] intent=退款退货 confidence=0.95 route=after_sales escalated=False
[node:after_sales_slot] scope=order order_id=1001
[node:after_sales_fetch_order] order_id=1001 ok=True
[node:after_sales_retrieve] scope=order queries=['真无线降噪耳机七天无理由退货条件是什么', '耳机已签收后多长时间内可以申请退货', '耳机退货产生的运费由谁承担', '哪些情况耳机不适用七天无理由退货'] n_evidence=10 top1_score=0.7726 pooled=False
[node:agent] route=after_sales steps=0/5 ... tools=['suggest_actions']
[node:tools] tools=['suggest_actions'] actions=['refund']
[node:turn_log] route=after_sales intent=退款退货 steps=2 tokens=3561 actions=['refund']
```

第三轮 `intent=物流`,指代与多轮切换全对。

### 验收 2 怪问题落「其他」

```bash
printf '{"user_id":"ch06-demo2","message":"帮我写一首诗"}' > body.json
curl -sN --noproxy '*' -X POST localhost:8000/api/chat -H "Content-Type: application/json" --data-binary @body.json
grep "node:" /tmp/uvicorn.log | tail -3
```

实测:`[node:classify_intent] intent=其他 confidence=1.0 route=knowledge` → 知识路零证据 →
`reply(kind=fallback)` + `low_conf` 帧,JSON 稳定可解析。

### 验收 3 「这个能退吗」:补全指代 → 订单卡片 → resume 续跑

```bash
printf '{"user_id":"ch06-demo3","message":"这个能退吗"}' > body.json
curl -sN --noproxy '*' -X POST localhost:8000/api/chat -H "Content-Type: application/json" --data-binary @body.json
# → meta → order_options(items=[1001/1002/1003 三张卡片])→ done(图暂停,无回复正文)
# 日志:[node:after_sales_slot] scope=order order_id=None (历史线索=False)

printf '{"conversation_id":"<cid>","user_id":"ch06-demo3","message":"已选择订单 1001","resume":{"order_id":"1001"}}' > body.json
curl -sN --noproxy '*' -X POST localhost:8000/api/chat -H "Content-Type: application/json" --data-binary @body.json
# → sources(政策证据)→ deltas(这一单能否退)→ actions(refund, order_id=1001)→ done
```

实测 resume 日志:`[node:after_sales_fetch_order] order_id=1001 ok=True` →
`[node:after_sales_retrieve] ... n_evidence=10 top1_score=0.9773` →
`[node:agent] route=after_sales ... tools=['suggest_actions']` → `actions=['refund']`,
同一会话 `turn_log` 只落一轮。

resume 失效(进程重启/中断已被消费)返回 409 `订单选择已失效,请重新提问`;
暂停中直接发新消息 → 服务层丢弃待定中断后按新轮处理。

### 验收 4 退款单:固定原因下拉 + 落 tickets 表

```bash
curl -s --noproxy '*' localhost:8000/api/refunds/reasons
# → {"reasons":["质量问题","商品破损","发错货","少发漏发","七天无理由","不想要了","其他"]}

printf '{"conversation_id":"<cid>","order_id":"1001","reason":"七天无理由"}' > body_refund.json
curl -s --noproxy '*' -X POST localhost:8000/api/refunds -H "Content-Type: application/json" --data-binary @body_refund.json
# → {"ticket_no":"T20261018010","message":"退款申请已提交,工单号 T20261018010"}

docker exec cs-ch02-mysql mysql -uroot -pcs_root_2026 --default-character-set=utf8mb4 ai_customer_service -e \
  "SELECT ticket_no,ticket_type,description,status FROM tickets ORDER BY created_at DESC LIMIT 2;
   SELECT id,status FROM conversations WHERE id=<cid>;"
```

实测:工单行 `T20261018010 | 售后 | 退款申请|订单:1001|原因:七天无理由 | 待处理`,
会话 `1107` 状态仍「进行中」(退款申请只建单、不转人工)。

浏览器端界面(Vibe Coding):聊天流内订单卡片(点选置灰、自动回填「已选择订单 X」、
同一气泡继续输出判定);`actions` 含 `refund` 时出「申请退款」按钮 → 展开内联表单
(订单号只读、原因下拉、提交)→ 系统提示工单号并锁定表单;暂停中发新消息会取消待选卡片。

## ch06 测试与评估

```bash
NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run pytest -q
# 实测 547 passed、0 failed(MySQL+Milvus 起齐时集成用例实跑;库没起自动 skip)
# 集成测试会清空知识库(ch03 起惯例):跑完先 build_knowledge --rebuild 恢复演示态

NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run python evals/run_ch06_eval.py
# 意图/指代/扩写评估集:16 组 21 轮意图 + 8 条扩写;真模型逐轮 PASS/FAIL,退出码 0/1
```

## SSE 帧一览(ch06 新增 order_options;actions 扩展 refund)

`delta` / `tool` / `sources` / `low_conf` / `reply` / `actions`(ch05 起)之外,ch06 新增:

- `order_options`:`{"type":"order_options","conversation_id":str,"items":[{"order_id","title","status","amount","signed_at"}]}`
  —— 售后槽位缺订单号时由服务层从 `__interrupt__` 翻译发出,随后流以 `done` 结束(图暂停);
  前端点选后带 `resume: {"order_id": ...}` POST `/api/chat` 续跑。
- `actions` 扩展:`options` 含 `refund` 时附 `order_id`;`human`/`ticket` 事件形状不变。

---

# ch05 LangGraph Workflow 编排(意图路由 + ReAct 主力 Agent)

> ch05 把 ch02 起的手写编排(ChatService)退役,`/api/chat` 唯一编排换成 LangGraph 图:
> 七类意图路由四出口——知识路(检索预取 + 证据闸)、业务路(图内手绘 ReAct 环主力 Agent,
> 查订单/物流/售后,步数/token 双停止条件防跑飞)、投诉/闲聊两模板路(固定话术,不进 LLM);
> 聊天页新增「转人工/建工单」双按钮,SSE 新增 `reply`/`actions` 事件(见文末帧一览)。

## 启动与建库

```bash
cp .env.example .env   # 若已配置 .env 则跳过(ch04 段评估三件套另需 JUDGE_MODEL 等)
uv sync
docker compose up -d   # MySQL 8.4 @3307 + Milvus standalone @19530(先起库,否则 fail-fast 拒启)
uv run python -m app.jobs.build_knowledge --rebuild   # 知识库为空(刚跑完测试/评估)时先恢复 43 块演示态
uv run uvicorn app.main:app --port 8000
```

**要看节点日志(验收 1/2/5)须让根 logger 可见**:uvicorn 默认日志配置不挂 root handler,
`[node:...]` INFO 行默认不出现(`--log-level info` 只作用于 uvicorn 自己的 logger,同样无效)。
验收演示用这条替代启动命令(节点行落 `/tmp/uvicorn.log`;想在控制台直接看,去掉末尾的
`2> /tmp/uvicorn.log` 即可——带重定向后控制台就不再输出):

```bash
NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run python -c \
  "import logging; logging.basicConfig(level=logging.INFO); import uvicorn; uvicorn.run('app.main:app', port=8000, log_config=None)" \
  2> /tmp/uvicorn.log
```

## 五条验收(curl;中文 body 走文件,见 ch02 段 Windows 注意)

### 验收 1 政策题:意图路由 + 强制检索节点

```bash
printf '{"user_id":"ch05-demo","message":"退货政策是什么"}' > body.json
curl -sN --noproxy '*' -X POST localhost:8000/api/chat -H "Content-Type: application/json" --data-binary @body.json
grep "node:" /tmp/uvicorn.log | tail -4
```

SSE 帧序 `meta` → `sources`(证据全集,前端角标 [n] 数据源)→ 多条 `delta`(回答带 [n] 角标,
引 7 天无理由退货、定制/生鲜除外等政策原文)→ `done`——**引证据作答,不是「【无法回答】」兜底**
(若兜底 → 知识库为空,先 `build_knowledge --rebuild`)。日志形如:

```
INFO:app.graph.nodes.preprocess:[node:classify_intent] intent=退款退货 route=knowledge
INFO:app.graph.nodes.retrieval:[node:retrieve_knowledge] n_evidence=10 top1_score=0.9607 thread_id=993
INFO:app.graph.nodes.agent:[node:agent] route=knowledge steps=0/5 tokens+1357 over_limit=False tools=[]
INFO:app.graph.nodes.turn_log:[node:log_turn] route=knowledge intent=退款退货 steps=1 tokens=1357 actions=[]
```

### 验收 2 订单物流题:ReAct 自调工具

```bash
printf '{"user_id":"ch05-demo","message":"订单 1001 的物流到哪了"}' > body.json
curl -sN --noproxy '*' -X POST localhost:8000/api/chat -H "Content-Type: application/json" --data-binary @body.json
grep "node:" /tmp/uvicorn.log | tail -5
```

SSE 帧序 `meta` → `delta`(开场白,可有可无)→ `tool(query_logistics) running` →
`tool done ok:true` → 多条 `delta`(承运商/运单号/最新动态)→ `done`;
日志见 `[node:agent] route=business ... tools=['query_logistics']`。

### 验收 3 投诉题:安抚话术 + 双按钮(行为分离)

```bash
printf '{"user_id":"ch05-demo","message":"我要投诉"}' > body.json
curl -sN --noproxy '*' -X POST localhost:8000/api/chat -H "Content-Type: application/json" --data-binary @body.json
```

SSE 帧序 `meta` → `reply(kind=complaint)`(安抚话术整帧)→
`actions(options=["human","ticket"], reason="complaint")` → `done`,零 tool/delta——投诉路不进 LLM。
聊天页气泡后挂「转人工」「建工单」两钮:转人工纯前端模拟(系统提示条 + 客服气泡,零网络请求);
建工单 POST /api/tickets 落 tickets 表(curl 等价复现,cid 填上面 `meta` 帧里的 conversation_id):

```bash
printf '{"conversation_id":"<meta 帧里的 cid>","description":"我要投诉","ticket_type":"投诉"}' > body_ticket.json
curl -s --noproxy '*' -X POST localhost:8000/api/tickets -H "Content-Type: application/json" --data-binary @body_ticket.json
# → {"ticket_no":"T20261009011","message":"工单已创建,人工客服会尽快联系您"}(票号为日期+当日序号);查库确认(建单同时把会话置「已转人工」):
docker exec cs-ch02-mysql mysql -uroot -pcs_root_2026 --default-character-set=utf8mb4 ai_customer_service -e \
  "SELECT ticket_no, ticket_type, status, conversation_id, created_at FROM tickets ORDER BY created_at DESC LIMIT 5;"
```

### 验收 4 闲聊:固定话术零模型

```bash
printf '{"user_id":"ch05-demo","message":"你好呀"}' > body.json
curl -sN --noproxy '*' -X POST localhost:8000/api/chat -H "Content-Type: application/json" --data-binary @body.json
grep "node:" /tmp/uvicorn.log | tail -2
```

SSE 帧序 `meta` → `reply(kind=chitchat)`(「哈哈,和你聊天也很开心~ …」固定话术)→ `done`,
零 tool/delta/sources;日志 `[node:log_turn] route=chitchat intent=闲聊 steps=0 tokens=0`——意图识别之外零模型调用。

### 验收 5 复杂题:多步 ReAct

```bash
printf '{"user_id":"ch05-demo","message":"订单 1001 买的什么,现在到哪了"}' > body.json
curl -sN --noproxy '*' -X POST localhost:8000/api/chat -H "Content-Type: application/json" --data-binary @body.json
grep "node:" /tmp/uvicorn.log | tail -6
```

SSE 两条 tool 轨迹(`query_order` running/done + `query_logistics`
running/done)→ 多条 `delta`(商品 + 物流合答)→ `done`;日志形如:

```
INFO:app.graph.nodes.preprocess:[node:classify_intent] intent=订单 route=business
INFO:app.graph.nodes.agent:[node:agent] route=business steps=0/5 tokens+379 over_limit=False tools=['query_order', 'query_logistics']
INFO:app.graph.nodes.agent:[node:agent] route=business steps=1/5 tokens+767 over_limit=False tools=[]
INFO:app.graph.nodes.turn_log:[node:log_turn] route=business intent=订单 steps=2 tokens=1146 actions=[]
```

`[node:log_turn] steps=2` 即 agent⇄tools ≥2 步(本例模型一步并发两查、次轮收敛;分步串行则 steps=3,同样达标)。

## ch05 测试

```bash
NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run pytest -q   # 全量 379 passed、零 skip(MySQL+Milvus 起齐;库没起时集成用例自动 skip)
# 前缀防本机注册表系统代理被 httpx 拾取(集成用例含真 embed 外呼,同 ch04 段先例)
# ⚠️ 集成测试会清空知识库(ch03 起惯例):跑完先 --rebuild 恢复演示态,再做任何演示/验收
```

## SSE 帧一览(ch05 新增 reply/actions)

`delta`(流式正文)/ `tool`(工具徽章,ch02 起)/ `sources`(检索证据角标,ch04 起)/
`low_conf`(拒答入池提示,ch04 起)之外,ch05 新增两帧:`reply` 携带固定话术整文
(`kind`=complaint/chitchat/fallback,前端整帧渲染不逐字)、`actions` 携带建议动作按钮组
(`options`=human/ticket 子集,`reason`=complaint/agent)——投诉出口固定给双动作,业务路由
Agent 的 suggest_actions 控制工具(零副作用,只记录不执行)按需给。

---

# AI 客服系统 · ch02 Function Calling 工具链

> ch01 纯对话 + ch02 单轮工具调用:模型自己决定调什么工具(查订单/商品/物流、FAQ 检索、建人工工单),
> 聊天页气泡内显示工具轨迹徽章;会话与消息(含工具调用)全量落 MySQL(Docker)。

## 启动(ch02 起:先起库再起服务,否则 fail-fast 拒启)

注意 8001 落 Windows 保留端口段(winerror 10013),应用固定走 8000。启动流程(聊天页 `/`、知识库管理页 `/kb`):

```bash
cp .env.example .env   # 填入真实 key(若已配置 .env 则跳过)
uv sync
docker compose up -d   # MySQL 8.4 @ 宿主机 3307;首建自动执行 sql/ch02.sql(建表+faq 测试数据)
uv run uvicorn app.main:app --port 8000
```

浏览器打开 <http://127.0.0.1:8000> 即聊天页。注意:本机若设置了 `http_proxy`(哪怕代理已失效),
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

---

# ch03 RAG 知识库(向量语义检索)

> ch03 把 `query_faq` 的内部实现从 ch02 的关键词查表升级为向量语义检索:知识文档结构感知切分,
> MySQL `knowledge_chunks` 当原文权威源、Milvus 集合 `knowledge` 存向量;历史对话 LLM 挖 QA 对沉淀入库。
> **工具入参出参契约不变**;ch02 验收里「邮费是多少」0 命中漏召回在本章翻正。

## ⚠️ 先读:集成测试会清空知识库

跑 ch03 集成测试会清空共享知识表(`tests/conftest.py` 的 `clean_knowledge_tables` fixture,测前 DELETE 两表)
——**这是共享 MySQL 测试设计的代价。任何演示/验收/评估前,先重建知识库恢复演示态:**

```bash
uv run python -m app.jobs.build_knowledge --rebuild
```

## 启动与建库

```bash
cp .env.example .env   # ch02 三件套之外必须补 EMBED_API_KEY(https://cloud.siliconflow.cn 注册,bge-m3 免费额度)
docker compose up -d   # MySQL 8.4 @3307 + Milvus standalone @19530(etcd/minio 是 Milvus 依赖)
# 首建数据卷:compose 自动执行 sql/ch02.sql + sql/ch03.sql,无需手工建表。
# 存量卷(ch02 时代建的,initdb 只在首建跑)手工灌一次 ch03 表:
docker exec -i cs-ch02-mysql mysql -uroot -pcs_root_2026 ai_customer_service < sql/ch03.sql

uv run python -m app.jobs.build_knowledge            # Phase A 文档切块落库(pending)+ Phase B 向量化回填(done)
uv run python -m app.jobs.build_knowledge --rebuild  # 编辑 .md 后全量重建:DELETE 清表 + drop Milvus 集合
                                                     # (--rebuild 连挖矿入库的 QA 一并清,重跑 mine_qa 可恢复)
```

预期 `[done]` 行:样例四份文档(售后手册 7 + 商品FAQ 14 + 商品规格手册 13 + 退货政策 9)共 **43 块**全量入库并向量化。

## 挖矿演示(对话挖知识)

```bash
uv run python -m app.jobs.seed_conversations   # 灌 6 段 seed 多轮对话(幂等:先删 seed-* 旧会话再插)
env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY PYTHONIOENCODING=utf-8 \
  uv run python -m app.jobs.mine_qa            # 单轮:分批抽 QA → 暂存 → 两层去重 → 入库 pending → 共享 Phase B
```

输出可 grep:
- `[mine]` 行:批号(UTC 时间戳-短 uuid,与 `qa_extraction_staging.batch_no` 可关联)+ 本批会话数与抽出对数(产出率);
- `[done]` 行:JSON stats(`conversations/extracted/kept/discarded/inserted/vectorized`),`ensure_ascii=False` 直接可读。

**首次挖矿 `discarded: 0` 是预期**,不是去重失灵:挖矿问法是 LLM 改写后的独立问句,与库内问法只可能语义相近、
不会归一化相等,精确去重层对全新库无可丢;去重正确性(暂存内互重 + 对已存行逐行)由集成测试证明。
`--loop N` 常驻循环(间隔分钟,**N 须 ≥1,传 0 会被 argparse 直接拒绝**——防 sleep 退化 0 变紧循环刷 API);
`--clean` 单轮跑完后清空暂存表(默认保留,可追溯)。

## 验收(聊天页或 curl)

问「邮费是多少」:SSE 帧序 `meta` → `tool(query_faq) running` → `tool done ok:true` → 多条 `delta` → `done`,
回答引用邮费政策(普通订单单笔实付满 99 元包邮、未满收 8 元,生鲜满 199 包邮等)。ch02 时代该问法 0 命中
按一般规则作答,本章翻正为真召回。

```bash
curl -sN --noproxy '*' -X POST localhost:8000/api/chat -H "Content-Type: application/json" \
  --data-binary @- <<'EOF'
{"user_id":"ch03-demo","message":"邮费是多少"}
EOF
```

## 测试与评估

```bash
uv run pytest -q                                  # 全量(含真 MySQL/Milvus 集成;库未起时集成用例自动 skip)
env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY PYTHONIOENCODING=utf-8 \
  uv run python evals/run_tool_eval.py            # 3 条真模型工具链;ch03 后「邮费是多少」期望 ≥1 行
env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY PYTHONIOENCODING=utf-8 \
  uv run python evals/run_retrieval_eval.py       # 12 条标注问法(含换说法),断言目标块落 top-K
env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY PYTHONIOENCODING=utf-8 \
  uv run python evals/run_extraction_eval.py      # 挖矿抽取标注比对(3 抽 / 2 不抽)
```

三个评估脚本共同前置:compose 起库 + `build_knowledge` 已跑完——检索评估与 tool eval 的 faq case 都吃知识库数据,
**知识库为空(如刚跑完集成测试)必翻红**;退出码全过 0、有败 1。

## 故障排查

- **出站代理**:本机设了 `http_proxy`(哪怕代理已失效)→ uvicorn/评估脚本出站调模型与嵌入 API 会 502,
  curl 访问 localhost 也走代理挂起——python 进程用 `env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY` 前缀,
  curl 加 `--noproxy '*'`。
- **Windows Git Bash 中文乱码**:python 控制台输出 GBK 乱码时加 `PYTHONIOENCODING=utf-8`,
  与 env -u 并用:`env -u http_proxy -u https_proxy PYTHONIOENCODING=utf-8 uv run ...`;中文 body 走文件(见上文 Windows 注意)。
- **SiliconFlow 401**:`EMBED_API_KEY` 未配或过期——`.env` 必填(见 `.env.example` ch03 段),在线部署缺 key 时工具调用才失败(装配期不依赖)。
- **Milvus 连不上**:gRPC 端口 `19530`,`docker compose ps` 看 `cs-ch03-milvus` 是否 healthy(9091 只在容器内做健康检查,不映射宿主机)。
- **实现注记(勿改坏)**:Milvus 写入必须 **upsert 不得 insert**——insert 不查重主键会产生重复行,覆盖语义的幂等
  (Phase B 中断重跑同 pk 重写闭环)依赖 upsert;pymilvus 官方文档核实。

---

# ch04 混合检索 + 重排 + 评估体系

> Milvus 原生 BM25(chinese analyzer)+ dense 双路 Top-50 → RRF 融合 → bge-reranker-v2-m3 精排 Top-10;
> 回答带 [n] 引用角标可点回原文;检索/自评双闸拒答落低置信度问题池;
> 60 题评估集 × 四策略对比 → `/rag-eval` 报告页(只读产物,不重算)。
>
> (注:ch09 于 2026-11-12 追加 D_oob_hard 15 条校准专用题后共 75 题;ch04 报告口径仍取原 50 可答题 + 10 应拒题)

## 启动前置(必读:一次 schema 迁移)

ch04 把 Milvus 集合从 ch03 的 `{id, vector}` 升为五字段 v2 schema(id/text+BM25/sparse/vector/category)。
**存量数据是旧 schema,任写路径会 fail-fast 报 SchemaMismatchError 并提示重建**——一次性恢复:

```bash
docker compose up -d
uv run python -m app.jobs.build_knowledge --rebuild   # 清两库 + 重建 43 块到 v2 schema
```

rebuild 后:模型问题(BM25 命中型号如 MH-LP100)、混合检索、重排、引用角标全部生效。

- (存量库)低置信度池 2026-10-06 起新增 `original_question` 栏两栏留存(检索闸行:raw_question=模型蒸馏关键词 / original_question=用户原话;自评闸行两栏同源)——已有数据卷手工执行一次:
  `docker exec cs-ch02-mysql mysql -uroot -pcs_root_2026 --default-character-set=utf8mb4 ai_customer_service -e "ALTER TABLE low_confidence_questions ADD COLUMN original_question TEXT NULL COMMENT '用户原话;检索闸行 raw_question 存模型蒸馏关键词,此栏存原始问法' AFTER raw_question"`
  (首建卷的 `sql/ch04.sql` 已含该列,无需操作)。

## 评估:四策略对比报告

```bash
# 本机 Windows 注意:注册表系统代理会被 httpx 自动拾取(转发 ark/豆包 TLS 必断),
# 必须 NO_PROXY=* 前缀;curl 不读注册表代理,探活会误导
NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run python evals/run_rag_eval.py
# 加 --skip-gen 只跑确定性两段(不碰生成/裁判),生成段按「本次未完成」落半份,退出码 0
```

- 分钟级(检索/生成并发 5,单调用 45s 超时);产物 `data/rag_eval.json`(gitignore,各环境自生成)
- 指标口径(对齐参考实现):命中判 section_path;Recall@5 按「证据组」部分分;MRR 每组名次倒数取平均;
  证据覆盖度 = 标准要点在 Top-K 证据里的逐字比例;答案覆盖度由裁判数要点;D 桶走真工具(检索闸)放行后
  再按线上同款指令生成判自评拒答(双闸合并);D 桶非拒答答案再过忠实度裁判:守据回答计入正确,编造计入失败(2026-10-06 起)
- 评估集 `evals/rag_eval_set.jsonl` 60 题 × 5 桶(A 政策 10 / B 型号 10 / C 口语 10 / D 库外 10 /
  E 多跳 20;E_multi 为扩集桶,结构校验下限 10),每题标 expect_section +
  expect_points(E_multi 标 expect_sections_all);结构校验:
  `uv run python evals/validate_rag_eval_set.py`(要点逐字在库/判松警告/退出码 0/1)
  (ch09 于 2026-11-12 追加 D_oob_hard 15 条校准专用题后共 75 题;ch04 报告口径仍取原 50 可答题 + 10 应拒题)
- 失败语义:单调用超时重试一次,仍失败记「未评上」(不记 0 分);上游全挂时整段 `generation=null` 落半份,
  检索段照常,页面生成区标「本次未完成」,补跑即齐
- 模型可换:`.env` 的 `LLM_MODEL`(生成/改写)与 `JUDGE_MODEL`(裁判,留空取 LLM_MODEL)

## /rag-eval 报告页

`http://127.0.0.1:8000/rag-eval` —— 七块:报告头 / 四 KPI / 检索质量(三指标切换 + 读图)/
生成质量(覆盖度/忠实度/正确处置率圆环)/ 完整数据(汇总表 + 编造个案折叠)/
编造个案台账(两口径幻觉率 + 页签 + 分页 + 处置)/ 就地重跑(确认后走 `/api/jobs` name=`eval-rag`,
日志窗口轮询,完成自动刷新)。

- **页面只读产物**:所有数字来自 `data/rag_eval.json`,与终端跑的是同一份,无第二个真相
- 没跑过 → 页面「去跑一次」卡片(不是白屏);产物写坏按没跑过处理

## 聊天页:引用角标与反馈

问政策题(如「退货政策是什么」):回答中的 [n] 是**可点角标**——点开看来源 chunk 的
章节路径/问题/答案原文/分类与相关度;点外部关闭。每条回答左下角 👍/👎:点击点亮 +
「已反馈」+ 一次性锁定(纯前端内存态,为数据飞轮留入口,本章不落库)。

库外问题(如「你们卖手机吗」)会得到以「【无法回答】」开头的明确拒答(橙条 +「已记录待补知识」标签),
问题同时落入低置信度池。

## 低置信度池与编造个案台账(MySQL)

```bash
docker exec cs-ch02-mysql mysql -uroot -pcs_root_2026 --default-character-set=utf8mb4 ai_customer_service -e \
  "SELECT id, raw_question, original_question, source, reason, created_at FROM low_confidence_questions ORDER BY id DESC LIMIT 10;"
docker exec cs-ch02-mysql mysql -uroot -pcs_root_2026 --default-character-set=utf8mb4 ai_customer_service -e \
  "SELECT eval_id, bucket, status, seen_count, last_seen_at FROM faith_cases ORDER BY last_seen_at DESC;"
```

- `low_confidence_questions.source`:检索闸=`retrieval_low_conf` / 自评闸=`self_check`(用户反馈=`user_feedback` 预留飞轮)
- `faith_cases` 跨轮累计:一题一行,再判快照更新 + seen_count+1;已解决复发自动退回未解决

## ch04 故障排查

- **模型调用 TLS 断/全挂而 embed 正常**:注册表系统代理坑(见上)——所有真跑命令加 `NO_PROXY='*' no_proxy='*'`
- **SchemaMismatchError**:旧 schema 集合——`build_knowledge --rebuild` 一次恢复(见启动前置)
- **评估产物读不到**:跑过才有;`data/rag_eval.json` 缺失/半截 → 页面按「没跑过」处理属预期
- **页面重跑 409**:已有作业在跑(JobRunner 全局串行)——等日志窗里的作业收尾再点

## 本章不做与挂账(移交后续章节)

- 指代消解、多轮改写(用户定死不做)
- 满意度信号未落库(纯前端采集,数据飞轮后续章节接)
- `low_confidence_questions` 的归并/派生(ch09 数据飞轮)
- D09 类 deny 词表语义缺口(语义拒答靠自评闸,词表校验覆盖不到——评估集校验脚本已就地注明)
- 评估 b 段镜像检索闸口径(2026-10-05 T20 起):`oob_correct_rate` 按生产真实行为(双闸 + 守据回答)测量

---

# ch08 即插即用工具系统(ToolSpec 登记表 + MCP 双 Server + 写工具确认 + 审计)

> ch08 把「有哪些工具可给模型用」收口成一份进程内登记表 `ToolSpec`(name / description /
> JSON Schema / kind=read|write / source=builtin|mcp / mcp_server / 可调用体),所有调用
> 走同一个执行引擎 `ToolRegistry`:Schema 校验 → 权限门(写工具未确认即拒,工具零调用)
> → 超时/重试分诊(只读暂时性故障重试 `TOOL_MAX_RETRIES` 次,写操作恒 0 重试)→ 格式化
> → `tool_audit_logs` 落一条终态。内置工具按文件插件化——`app/tools/plugins/` 下暴露
> `build(ctx)` 即被 `discover_plugins` 收录;外部工具经 MCP(Streamable HTTP)每轮现拉清单,
> 两个 Server(物流 8765 / 售后 8766)加工具只需重启该 Server,客服服务不重启。写工具
> (`create_ticket`)走 `interrupt` 预览卡:确认才执行、取消落「权限拒绝」审计。

```
模型 tool_calls ─► ToolRegistry.execute
                     ├─ 查工具/取 spec(缺省 builtin 只读)
                     ├─ validate_args(JSON Schema,不合 → 校验拦下,不执行不重试)
                     ├─ kind=write 且未 confirmed → 权限拒绝(工具零调用)
                     ├─ asyncio.wait_for(超时)→ 暂时性故障重试;写操作 0 重试
                     ├─ ToolMessage(错误也兜成 JSON 文本,execute 永不抛)
                     └─ ToolAuditRepo.log → tool_audit_logs(每次 execute 恰一条终态)

工具面 = 内置插件(启动快照 + 每轮覆盖) + MCP 清单(每轮现拉,重名 MCP 覆盖内置)
         app/tools/catalog.py / runtime.py          app/tools/mcp_client.py
```

## 启动与建库

```bash
cp .env.example .env   # 若已配置 .env 则跳过
uv sync
docker compose up -d   # MySQL 8.4 @3307 + Milvus standalone @19530

# ch08 审计表(一次性;compose 的 initdb 只挂 ch02/ch03 两个文件)
docker exec -i cs-ch02-mysql mysql -uroot -pcs_root_2026 --default-character-set=utf8mb4 ai_customer_service < sql/ch08.sql

# 两个 MCP Server 各开一个终端(Streamable HTTP,路径 /mcp)
uv run python -m mcp_servers.logistics_server      # 物流   @8765
uv run python -m mcp_servers.after_sales_server    # 售后   @8766

# 客服服务(第三个终端;NO_PROXY 前缀防本机注册表系统代理被 httpx 拾取)
NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run uvicorn app.main:app --port 8000
```

ch08 新增配置(均可不配,走缺省):

| 配置项 | 缺省 | 含义 |
|---|---|---|
| `MCP_LOGISTICS_URL` | `http://127.0.0.1:8765/mcp` | 物流 MCP Server 地址 |
| `MCP_AFTER_SALES_URL` | `http://127.0.0.1:8766/mcp` | 售后 MCP Server 地址 |
| `MCP_TOOL_LIST_TIMEOUT_SECONDS` | `5.0` | 每轮清单刷新预算,超时按刷新失败回退上次快照 |
| `MCP_CALL_TIMEOUT_SECONDS` | `10.0` | MCP 工具调用超时(内置工具沿用 `TOOL_TIMEOUT_SECONDS`) |
| `TOOL_MAX_RETRIES` | `2` | 只读工具暂时性故障重试次数;写操作恒 0(ch02 既有键,ch08 起用于只读重试) |

> `tool_audit_logs` 必须先 apply `sql/ch08.sql`(审计是旁路:表缺失只 WARN,不影响工具调用,
> 但验收 4/5/6 看不到行)。MCP Server 没起时服务照常启动:清单刷新失败只 WARN、用上次快照,
> 物流/售后工具暂时缺席。

## 六条验收(命令 + 预期)

curl 的 Windows Git Bash 注意见 ch02 段(中文 body 走文件、`--noproxy '*'`)。

> 验收 1/3 的确定性部分(插件发现、MCP 工具清单)可离线验证;「Agent 真的调它」需要
> 问法走到**业务路**(「订单」意图)——意图判成「其他」会走知识路,不经过 Agent 工具面。

### 验收 1:echo 演示工具(新增一个文件即可用)

`app/tools/plugins/echo_demo.py` 只暴露 `build(ctx)` 返回 `ToolSpec.make(echo)`,无需改任何
装配代码。重启客服服务后:

```bash
# 确定性部分:插件发现 + 目录收录(不起服务也能跑)
uv run python -c "
from app.core.config import get_settings
from app.tools.catalog import PluginContext, ToolCatalog, discover_plugins
specs = [s for build in discover_plugins() for s in build(PluginContext(get_settings()))]
cat = ToolCatalog(specs)
print(cat.names(), 'echo' in cat.names(), cat.get('echo').kind)"
# → ['query_order', 'query_product', 'echo'] True read

# 需要真模型 + 图:带「订单 1001」把意图拉到业务路
cat > /tmp/ch08_a1.json <<'JSON'
{"user_id":"ch08-accept1","message":"帮我查一下订单 1001,顺便调用 echo 工具回显 hello"}
JSON
curl -sN --noproxy '*' -X POST http://127.0.0.1:8000/api/chat -H "Content-Type: application/json" \
  --data-binary @/tmp/ch08_a1.json
```

预期 SSE:先 `tool(query_order) running/done ok:true`、再 `tool(echo) running/done ok:true`,
回复正文含 `echo 回显:hello`;审计两行 `tool_source=builtin`、`mcp_server=NULL`。

### 验收 2:物流 MCP(内置同名工具已下线,清单只剩 MCP 那份)

先起 `mcp_servers.logistics_server`,再:

```bash
cat > /tmp/ch08_a2.json <<'JSON'
{"user_id":"ch08-accept2","message":"订单 1001 的包裹到哪了?"}
JSON
curl -sN --noproxy '*' -X POST http://127.0.0.1:8000/api/chat -H "Content-Type: application/json" \
  --data-binary @/tmp/ch08_a2.json
```

预期:`tool(query_logistics) running/done ok:true`,回复含顺丰运单号与轨迹;审计行
`tool_name=query_logistics, tool_source=mcp, mcp_server=logistics`。停掉物流 Server 再问,
服务不崩(清单回退上次快照,日志 WARN「清单刷新失败」)。

### 验收 3:Server 加工具只重启该 Server(示例 `query_invoice`)

在 `mcp_servers/after_sales_server.py` 加一个工具(演示用,验收后可不留):

```python
@mcp.tool()
async def query_invoice(order_id: str) -> str:
    """查询订单发票开具状态(是否已开票、发票类型、开票日期)。用户询问「发票开了吗/发票进度」时调用。
    Args:
      order_id: 订单号,可选 1001 / 1002 / 1003
    """
    data = _AFTER_SALES.get(order_id)
    if data is None:
        return _not_found(order_id)
    return json.dumps({"order_id": order_id, "invoice_issued": True,
                       "invoice_type": "电子普通发票", "invoice_date": "2026-10-16"},
                      ensure_ascii=False)
```

**只重启售后 Server**(重跑 `uv run python -m mcp_servers.after_sales_server`),客服服务
(uvicorn)保持不动,然后:

```bash
cat > /tmp/ch08_a3.json <<'JSON'
{"user_id":"ch08-accept3","message":"我买的订单 1001,能帮我看看发票开了吗?"}
JSON
curl -sN --noproxy '*' -X POST http://127.0.0.1:8000/api/chat -H "Content-Type: application/json" \
  --data-binary @/tmp/ch08_a3.json
```

预期:不出现在旧清单里的 `tool(query_invoice) running/done ok:true` 当轮即被调用,回复带
发票类型/开票日期;审计行 `tool_source=mcp, mcp_server=after_sales`。加工具前已起的客服进程
一行未改——这就是「Server 侧扩展与客服服务解耦」。

### 验收 4:建单确认(预览卡 → resume 确认 → 落库)

```bash
cat > /tmp/ch08_a4.json <<'JSON'
{"user_id":"ch08-accept4","message":"帮我建个工单,订单 1001 的耳机右耳有杂音,要求售后处理"}
JSON
curl -sN --noproxy '*' -X POST http://127.0.0.1:8000/api/chat -H "Content-Type: application/json" \
  --data-binary @/tmp/ch08_a4.json
```

预期:流以 `ticket_preview` 帧结束(无 `delta`、无正文),形状
`{"type":"ticket_preview","conversation_id":str,"ticket_type":"售后","description":str}`——
图在 `ticket_confirm` 节点 `interrupt` 挂起,此时**未建单**。带会话 id 续跑确认:

```bash
cat > /tmp/ch08_a4_resume.json <<'JSON'
{"conversation_id":"<上一步 meta 里的 id>","user_id":"ch08-accept4","message":"已确认","resume":{"confirmed":true}}
JSON
curl -sN --noproxy '*' -X POST http://127.0.0.1:8000/api/chat -H "Content-Type: application/json" \
  --data-binary @/tmp/ch08_a4_resume.json
```

预期:续跑回复含工单号(如 `T20261111053`);查库:

```sql
SELECT tool_name, status, retry_count FROM tool_audit_logs WHERE conversation_id = <cid>;  -- create_ticket 成功 0
SELECT ticket_no, ticket_type FROM tickets WHERE conversation_id = <cid>;                   -- 一行已落库
SELECT status FROM conversations WHERE id = <cid>;                                          -- 已转人工
```

### 验收 5:取消审计(不建单,落「权限拒绝」)

```bash
cat > /tmp/ch08_a5.json <<'JSON'
{"user_id":"ch08-accept5","message":"那就帮我建个工单吧,问题描述是订单 1002 物流太慢,请售后跟进"}
JSON
curl -sN --noproxy '*' -X POST http://127.0.0.1:8000/api/chat -H "Content-Type: application/json" \
  --data-binary @/tmp/ch08_a5.json
# 拿到 ticket_preview 与 cid 后:
cat > /tmp/ch08_a5_resume.json <<'JSON'
{"conversation_id":"<cid>","user_id":"ch08-accept5","message":"取消","resume":{"confirmed":false}}
JSON
curl -sN --noproxy '*' -X POST http://127.0.0.1:8000/api/chat -H "Content-Type: application/json" \
  --data-binary @/tmp/ch08_a5_resume.json
```

预期:回复「本次未创建工单」;`tickets` 该会话 0 行;审计一行
`create_ticket / status=权限拒绝 / error_message=写操作 create_ticket 需确认后执行…`。
(挂起中直接发新消息 = 放弃确认,同样补一条「权限拒绝」审计。)

### 验收 6:执行引擎审计演示(两个假工具,不碰模型与 Server)

```bash
PYTHONIOENCODING=utf-8 uv run python scripts/ch08_demo_audit.py   # 中文状态列防 Windows 控制台乱码
```

预期(实测输出,`duration_ms` 随机器抖动):

```
slow_read  ok=False  result={"error": "timeout", "detail": "工具 slow_read 执行超时(0.1s)"}
slow_write ok=False result={"error": "timeout", "detail": "工具 slow_write 执行超时(0.1s)"}
tool_call_id=ch08_demo_read / ch08_demo_write
tool_name   status  retry_count  duration_ms
slow_read   超时      2            311
slow_write  超时      0            110
PASS: slow_read retry_count=2 / slow_write retry_count=0
```

只读工具按暂时性故障重试满 `max_retries=2`(共 3 次尝试),写工具恒 0 重试(超时未必没执行,
重复执行比失败更糟);脚本自清理它写下的两行,重复运行不累积;退出码 0=符合预期。

## 审计查询

```sql
SELECT tool_name, status, retry_count, duration_ms, error_message, created_at
FROM tool_audit_logs ORDER BY id DESC LIMIT 20;
```

```bash
docker exec cs-ch02-mysql mysql -uroot -pcs_root_2026 --default-character-set=utf8mb4 ai_customer_service -e \
  "SELECT tool_name, tool_source, mcp_server, status, retry_count, duration_ms FROM tool_audit_logs ORDER BY id DESC LIMIT 20;"
```

- `status` 五态:成功 / 失败 / 超时 / 校验拦下 / 权限拒绝;每次 execute 恰一条终态
- `tool_source`:内置=`builtin` / MCP=`mcp`;`mcp_server` 只在 MCP 行有值
- `retry_count` 是**实际重试次数**(首次不算);写操作恒 0
- `result_summary` 截 500 字、`error_message` 截 512 字;审计写失败只 WARN,绝不影响调用结果

## 测试与评估

```bash
uv run pytest tests/ -q
# 实测 761 passed / 0 skipped(MySQL+Milvus 起齐时集成用例实跑;库没起自动 skip)
# ⚠️ 集成测试会清空知识库(ch03 起惯例):跑完先 build_knowledge --rebuild 恢复演示态

uv run python evals/run_ch08_intent_eval.py   # 建单/投诉请求的意图路由评估(真模型,10 条)
```

## 本章不做与挂账

- MCP Server 的进程守护/自动重启(本章只演示「加工具仅重启该 Server」的手工流程)
- 写工具的多步审批/回滚(预览卡只有一次确认,取消即终态)
- 审计表的归档与保留策略(`tool_audit_logs` 目前只增不删)

---

# ch09 可观测性 + 数据飞轮(Langfuse 全链路 trace + 证据置信闸 + 待审队列 + 评估趋势)

> ch09 给客服系统装上眼睛,再把答不上的问题变成改进燃料:自部署 Langfuse 接 LangGraph
> 编译产物(回调只挂一次),每轮请求可展开完整 trace;ch05 的「证据非空即过」升级为图级
> 证据置信闸;三个落池入口经飞轮进待审队列,人工通过即回写知识库;评估流水线按轮落表、
> 页面连成趋势。后台页 `/review` 承载队列审核、评估趋势与意图成本三块。

- **观测**:自部署 Langfuse(独立 compose)+ 编译期只挂一次 `CallbackHandler`;每轮 = 一条
  `chat-turn` trace,节点 span、`ChatOpenAI` generation(token/耗时)、`query_faq` 工具 span、
  `intent-tagged` 事件(意图标签)全在同一棵树里;意图经 `propagate_attributes` 打成
  `intent:<分类>` 标签,按意图汇总 token(`/review` 第 3 块 + CLI 脚本)。
- **飞轮**:三个入口(检索低置信 / 自检拒答 / 👎)统一落 `low_confidence_questions`(带
  当轮 Top5 召回快照)→ 落池即触发后台标准化 + 查重(`flywheel-process` 作业兜底)→
  `review_queue` 待审;通过 = 写知识块 + 向量化,驳回 = 终审不复活;查重命中只累加出现次数。
- **评估趋势**:`eval-trend` 作业复用 ch04 指标(hybrid_rerank × 可答四桶的 Recall@5 / MRR /
  Faithfulness),每轮写 `eval_runs`;`/review` 第 2 块按轮次画 spark + delta,下滑标红。

```
聊天请求 ─► LangGraph(compile 时挂 CallbackHandler,run_name=chat-turn)
              ├─ 节点 span(assemble_ctx / resolve_ctx / classify_intent / …)
              ├─ classify_intent ─► tag_intent:intent:<分类>(event 观测,零成本)
              ├─ query_faq(TOOL span)─► 检索闸(top1<0.11 落池)→ 图级置信闸(τ=0.5)
              │        └─ 拦下 ─► fallback_reply + low_conf 帧 + 落池
              └─ agent(GENERATION,usage/tokens)

三个落池入口 ─► low_confidence_questions(source=retrieval_low_conf/self_check/user_feedback)
   └─ 飞轮(落池即触发 + flywheel-process 作业兜底):标准化 → 查重 → review_queue
        └─ /review 审核:通过 = insert_chunks + run_phase_b 向量化 → 知识库可检索
```

## 启动与建库

```bash
cp .env.example .env   # 若已配置 .env 则跳过
uv sync
docker compose up -d                 # MySQL 8.4 @3307 + Milvus standalone @19530
docker compose -f docker-compose.langfuse.yml up -d   # Langfuse 观测栈(独立 compose 项目 cs-langfuse)
docker compose -f docker-compose.langfuse.yml ps      # 六个容器 healthy/up 才算起好

# ch09 建表 DDL(一次性;compose 的 initdb 只挂 ch02/ch03 两个文件,ch09 不在首建自动执行之列)
docker exec -i cs-ch02-mysql mysql -uroot -pcs_root_2026 --default-character-set=utf8mb4 ai_customer_service < sql/ch09.sql

# 客服服务(中文日志;NO_PROXY 前缀防本机注册表系统代理被 httpx 拾取)
NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run uvicorn app.main:app --port 8000
```

- Langfuse 首次启动要跑 Prisma / ClickHouse 迁移,约 **2–3 分钟**才 healthy;界面在
  **http://localhost:3000**,无头初始化已建好组织 `ch09` / 项目 `ch09-observability` /
  管理员 **admin@local.dev / ch09localpass**,免手工注册。宿主只发布 3000,postgres/
  clickhouse/redis/minio 一律不发布(5432/6379 被本机其它服务占用,排查用
  `docker compose -f docker-compose.langfuse.yml exec <svc> ...` 进容器)。
- 镜像全走 `docker.m.daocloud.io/` 前缀(本机直连 Docker Hub 不通);换回官方源只需删掉
  每个 `image:` 的前缀。`down -v` 可清空观测数据卷。
- 停栈:`docker compose -f docker-compose.langfuse.yml down`(不删卷)。
- **DB 变更**:新建 `review_queue`(待审队列)与 `eval_runs`(评估轮次)两张表,并给
  `low_confidence_questions` 加 `retrieved_chunks`(召回快照 JSON)与 `matched_review_id`
  (归并落点,外键)。DDL 未 apply 时审核/趋势接口 500(表不存在),飞轮落池照常。

ch09 新增配置(均可不配,走缺省):

| 配置项 | 缺省 | 含义 |
|---|---|---|
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` | 空(观测整体关闭) | 三键齐才启用;空 key 时不构造 client、不挂回调、不 import SDK,聊天/检索/飞轮照常 |
| `LANGFUSE_BASE_URL` | `http://localhost:3000` | 自部署 Langfuse 地址 |
| `EVIDENCE_CONFIDENCE_THRESHOLD` | `0.5` | 图级证据置信闸 τ:低于此分拦截并落池。**2026-11-12 校准未达标**:75 题评估集上推荐 τ=0.47,但库外误放 5/15=0.333 > 0.10、可答误拒 9/40=0.225 > 0.02,两目标互斥(可答最低分 0.102 低于库外最高分 0.790,该一维信号无可分阈值);故维持 0.5 占位。产物 `data/evidence_confidence_calibration.json` |
| `FLYWHEEL_MODEL` | 空(取 `LLM_MODEL`) | 飞轮标准化/查重模型;两次 LLM 各一次外呼,temperature=0 |
| `EVAL_INTERVAL_HOURS` | `0`(关) | 评估趋势定时器;>0 时生产形态每隔 N 小时经 `eval-trend` 作业跑一轮(与手动共用全局串行锁) |

`.env.example` 的 LANGFUSE 三键值与 compose 的 `LANGFUSE_INIT_*` 完全一致
(`pk-lf-ch09-local` / `sk-lf-ch09-local` / `http://localhost:3000`),起栈后直接可用。

## 六条验收(命令 + 预期)

curl 的 Windows Git Bash 注意见 ch02 段(中文 body 走文件、`--noproxy '*'`)。以下命令在
2026-11-12 的真栈(演示知识库 43 块 / Milvus 43,验收 3 通过后 44:44;Langfuse 4.78)上逐条
跑过,输出为实测。验收用到的行号/会话 id 是那一次的现场值,重跑时按自己的输出替换。

### 验收 1:Langfuse 全链路 trace(节点 / LLM / 工具 / 证据 / token / 耗时)

```bash
printf '{"user_id":"ch09-acc1","message":"你们的退货政策是什么"}' > a1.json
curl -sN --noproxy '*' -X POST http://127.0.0.1:8000/api/chat -H "Content-Type: application/json" --data-binary @a1.json
```

预期 SSE:`meta`(cid)→ `sources`(5 条证据)→ 60 帧 `delta` → `done`。然后打开
**http://localhost:3000** → 左侧 **Tracing → Traces**,按名字找 trace **`chat-turn`**(每轮
一条,session = conversation_id),展开可见(实测 trace `809fc3e1…`,18 个观测,总耗时 23.9s):

| 观测 | 类型 | 内容 |
|---|---|---|
| `chat-turn` | CHAIN | 根 span,run_name 生效 |
| `assemble_ctx` / `resolve_ctx` / `route_by_intent` / `after_sales_slot` / `route_after_slot` / `confidence_gate` / `gate_route` / `log_turn` | CHAIN | 节点 span |
| `classify_intent` / `agent`(内嵌 `ChatOpenAI`) | CHAIN / AGENT | generation 带 model=hy3、input/output token |
| `query_faq` | TOOL | 检索工具调用(10s 预算内)|
| `intent-tagged` | EVENT | tags=`["intent:退款退货"]`、metadata=`{intent, intent_confidence}` |

LLM 侧 3 条 GENERATION 合计 2,941 token(model `hy3`)。**CLI 兜底取证**(不起页面也能证
「trace 与标签都在」):

```bash
uv run python scripts/langfuse_intent_cost.py --days 1
# 能列出 intent 分堆行即证明 trace + intent 标签已落库(见验收 5 实测表)
```

> Langfuse 4.78 是 events-only 模式:`/api/public/traces` 与 `/api/public/observations` 返回
> 404,页面走内部 events 表;对外核对用 Metrics API(`GET /api/public/v2/metrics` +
> `query={"view":"observations","dimensions":[{"field":"traceId"}],...}`)或 ClickHouse 直查。

### 验收 2:库外问题 → 兜底话术 + 待审队列(原话 + 召回快照)

```bash
printf '{"user_id":"ch09-acc2","message":"你们支持以旧换新吗"}' > a2.json
curl -sN --noproxy '*' -X POST http://127.0.0.1:8000/api/chat -H "Content-Type: application/json" --data-binary @a2.json

# 落池后台已自动触发飞轮;补跑作业兜底(重复触发是安全的)
printf '{"name":"flywheel-process"}' > job.json
curl -s --noproxy '*' -X POST http://127.0.0.1:8000/api/jobs -H "Content-Type: application/json" --data-binary @job.json
curl -s --noproxy '*' http://127.0.0.1:8000/api/jobs/job-5   # → status done, [return] {'processed': 1, ...}

# 待审队列(中文状态须 percent-encode;Git Bash 直接写中文会被 shell 转成 GBK → 400)
curl -s --noproxy '*' "http://localhost:8000/api/review/queue?status=%E5%BE%85%E5%AE%A1"
curl -s --noproxy '*' http://localhost:8000/api/review/queue/706    # 详情
```

预期 SSE:`meta` → `reply`(`kind=fallback`,正文「【无法回答】这个问题我暂时没有找到可依据
的知识…」)→ `low_conf`(source=`retrieval_low_conf`)→ `done`。队列出现一行
**706「平台是否支持以旧换新」待审**;详情 `raws[0]` = 原话「你们支持以旧换新吗」、source
`retrieval_low_conf`、reason「重排 top1 分数 0.025 低于阈值 0.11」、`retrieved_chunks`
**5 条召回快照**(top1 = 换货流程怎么走 0.0248)。浏览器打开 **http://localhost:8000/review**
点该行,详情内联展开原话 + 5 张召回卡 + 预填答案的 textarea + 通过/驳回两钮。

### 验收 3:审核通过 → 同问再答对

```bash
printf '{"approved_answer":"支持,旧机折价后抵扣新机款项,以旧换新订单不支持七天无理由"}' > ap.json
curl -s --noproxy '*' -X POST http://127.0.0.1:8000/api/review/queue/706/approve \
  -H "Content-Type: application/json" --data-binary @ap.json
# → {"ok":true,"chunk_ids":[51920]}(写 knowledge_chunks + 向量化都成功才置「通过」)

# 同问再问
printf '{"user_id":"ch09-acc3","message":"你们支持以旧换新吗"}' > a3.json
curl -sN --noproxy '*' -X POST http://127.0.0.1:8000/api/chat -H "Content-Type: application/json" --data-binary @a3.json
```

预期:回复不再兜底,`sources` 的 **top1 = chunk 51920「人工审核补充 > 平台是否支持以旧换新」
score 0.9655**,正文按证据作答(实测:「我们支持以旧换新哦～旧机折价后可抵扣新机款项,但
以旧换新订单不支持七天无理由退货 [1]」)。向量化失败(嵌入上游/Milvus 挂)时接口 **502**
「写回知识库失败…状态未变可重试」,回滚本次插入的 pending 块,可原样重试。

### 验收 4:👎 → 问题池 `user_feedback` → 待审队列

聊天页点 AI 气泡下方的 **👎**(T15 已接后端):成功文案「已反馈,我们会补充知识」、双钮
锁定;失败(网络/非 2xx)提示「反馈提交失败,请稍后再试」且可重点。API 等价(同一轮
`question` 要与会话最新一轮一致,才能回捞到当轮召回快照):

```bash
printf '{"conversation_id":"4675","question":"你们支持以旧换新吗"}' > fb.json
curl -s --noproxy '*' -X POST http://127.0.0.1:8000/api/feedback -H "Content-Type: application/json" --data-binary @fb.json
# → {"ok":true,"pooled":true}

printf '{"name":"flywheel-process"}' > job.json
curl -s --noproxy '*' -X POST http://127.0.0.1:8000/api/jobs -H "Content-Type: application/json" --data-binary @job.json
```

预期:`low_confidence_questions` 新增 `source=user_feedback`、`reason=用户反馈未解决`、
`retrieved_chunks` 5 条(问题与当轮一致时;不一致/无 checkpoint → NULL,「尽力」边界)。
实测两次:① 对已通过的 706 同问点踩 → 查重命中 **不复活**,706 `occurrence_count` 1→2、
原话 1148 归并到 706;② 对「你们的退货政策是什么」(cid 4673)点踩 → 飞轮新建
**707「退货政策的具体内容是什么」待审**(原话「你们的退货政策是什么」,快照 5 条)——
`/review` 页待审页签可见。

### 验收 5:意图 token 汇总(页面 + 脚本)

`/review` 页第 3 块「意图成本 · 近 7 天」按 tokens 降序列表(首行标「← 最烧钱」;未配置
模型单价时成本列整体不摆 `$0.000000`,改一行「未配置单价」)。CLI 等价:

```bash
uv run python scripts/langfuse_intent_cost.py --days 1
# === 按意图 token 花销(近 1 天,数据源 Langfuse)===
# 意图          请求数    总tokens           成本
# 商品咨询          5     19,679     0.000000  ← 最烧钱
# 退款退货          5     13,327     0.000000
# 其他              2      7,745     0.000000
# 物流              1      3,927     0.000000
# JSON: {"days": 1, "items": [...]}
```

接口版:`curl -s --noproxy '*' "http://127.0.0.1:8000/api/review/intent-cost?days=1"` →
`{"days":1,"items":[...],"configured":true}`;未配置三键 → 503「Langfuse 未配置」。口径:
tags 只落在零成本的 `intent-tagged` EVENT 行,故实现是两条 Metrics 查询按 traceId join
(归属取 tags 行、token/cost 取同 trace 汇总行),单条查询会得到「每意图 0 token」的假账。

### 验收 6:评估流水线跑两轮 → 趋势可见

```bash
printf '{"name":"eval-trend"}' > trend.json
curl -s --noproxy '*' -X POST http://127.0.0.1:8000/api/jobs -H "Content-Type: application/json" --data-binary @trend.json
# → {"job_id":"job-8"};轮询 GET /api/jobs/job-8 直到 status=done(单轮 6–7 分钟,真模型)

# 第一轮 done 后再起第二轮
curl -s --noproxy '*' -X POST http://127.0.0.1:8000/api/jobs -H "Content-Type: application/json" --data-binary @trend.json
# → {"job_id":"job-9"};同样轮询

curl -s --noproxy '*' "http://127.0.0.1:8000/api/review/eval-runs?limit=5"
```

预期:每次 `POST` 都调真模型、跑 50 道可答题(hybrid_rerank 检索 + 忠实度裁判),耗时
分钟级;`eval_runs` 落两行,`/api/review/eval-runs` 新→旧返回,最新一行带 `delta`(相对
更旧一轮)与 `declining`;**http://localhost:8000/review** 第 2 块「评估趋势」每指标一行
CSS 柱状 spark(左旧右新、最新橙色),最新值与 delta(绿 ▲ / 红 ▼),下滑标红「下滑」。
实测两轮(2026-11-12):

```
#131 手动 50 题 recall_at_k=0.96 mrr=0.869 faithfulness=0.98  delta={} declining=[]
#132 手动 50 题 recall_at_k=0.96 mrr=0.869 faithfulness=0.94  delta={"recall_at_k":0.0,"mrr":0.0,"faithfulness":-0.04}
                                                             declining=["faithfulness"]
```

页面渲染后:`最近 2 轮` 徽标、Faithfulness 行 0.940 + 红 ▼ 0.040 + 「下滑」、两轮 spark。
兜底语义:检索与生成全失败、或集合在但全空 → 作业 failed、不写表,绝不落一片 0.00。

## 测试与评估

```bash
uv run pytest -q
# 实测 902 passed(MySQL+Milvus 起齐时集成用例实跑;库没起自动 skip)
# ⚠️ 集成测试会清空知识库(ch03 起惯例)与 ch09 三表(low_confidence / review_queue /
#    eval_runs):跑完先 `uv run python -m app.jobs.build_knowledge --rebuild` 恢复 43 块演示态,
#    再重做任何演示/验收

# 证据置信度阈值校准(分钟级,真检索 + 真模型;产物 data/evidence_confidence_calibration.json)
uv run python evals/_calibrate_evidence_confidence.py
# 2026-11-12 实测:推荐 τ=0.47 但验收目标未达标(库外误放 0.333 / 可答误拒 0.225),
# 退出码 2 = 未产出推荐;阈值维持 0.5。退出码 0 = 达标,1 = 索引漂移/数据错

uv run python evals/validate_rag_eval_set.py   # 评估集结构自检(75 题:五桶 + D_oob_hard 15)
```

## 本章不做与挂账

- 低置信度问题按主题归类的微调分类器(下一步)
- Langfuse 的告警、评分回写、数据集实验;评估趋势不替代 ch04 的四策略对比报告
- 多租户 / 鉴权(课程形态)
- 已通过审核的问题再次落池的「检索漏检」归因(只累加 `occurrence_count`,不复活、不新建)
- **τ 仍未校准**:D_oob_hard 扩集后 τ 可识别但两目标互斥——根因是 `compute_evidence_confidence`
  这一维信号判别力不足;下一步是引入第二证据信号(如 top1 与 topK 均值差 / 按 category
  分桶阈值),需 spec 变更后重跑校准
- `/review` 统计条「今日入池」走前端翻页拉全量(队列接口无日期过滤);队列无分页 UI
  (接口已支持 `page/page_size`)
- 意图成本归属查询 `row_limit=1000` 截断:维度含高基数 traceId 时极端量级下会先丢部分行
  (被截掉的 trace 可能表现为 count+1/tokens 0,课程规模不可达)
- 审核通过向量化「upsert 之后、backfill 之前」失败时,Milvus 可能留孤儿向量(读取路径缺行
  即滤,不进检索结果;清理需 store 加 delete 接口,另开任务)
- 检索工具闸(`query_faq` / `after_sales_retrieve` 内的 `_pool`)仍忽略落池返回的成败布尔,
  图节点按工具 `hint` 推断「已入池」:极端情况下(检索成功、同一请求内的入池 INSERT 失败)
  页面会显示「已记入待补知识池」而实际没写。图级闸已改为按真实返回值判定;工具闸这一路
  待下一章顺手统一
