# ch07 会话上下文管理(三层结构 + 后台摘要)· 设计文档

> 2026-10-31 · brainstorm 定稿待批。上游需求:用户需求书(7 项功能需求 + 验收 5 条)。
> 结构沿用前六章 spec:目标 / 决策记录 / 架构与数据流 / 各面契约 / 模块布局 / 测试与评估 / 验收映射 / 风险。

## 1. 目标与非目标

**目标**:把 ch02 一刀切滑窗(`trim_history` + `history_token_budget=3000`)升级为正经上下文管理——

1. 三层结构:层 1 附近原文、层 2 中距规则半压、层 3 远期分段梗概;边界 = 两个锚点 id(`summary_upto_msg_id` / `layer1_from_msg_id`),降级只挪 id 不搬数据;梗概落独立表 `conversation_summaries`,一段一行只追加。
2. 摘要全异步:层 2 攒到超预算才在后台起任务,压完追加新段、推进锚点、重建投影列,全程不阻塞当前轮回复。
3. 调模型上下文固定顺序拼装:纯净 system 打头 → 层 2 → 层 1 → 用户当前句 → 梗概+证据+订单数据合成一条挂在用户句之后 → 本轮 ReAct 在途消息;梗概绝不单独占一条 system(上游合并渲染 system 会废掉前缀缓存)。
4. token 预算从模型窗口倒推(可配置),启动自检,中文口径全链路统一。
5. 完整历史(checkpoint)与精简版(model_history)双轨互不影响。
6. 可观测:log/app.log 每轮 model_ctx / history_ctx,后台摘要任务全留痕。
7. 前端多会话侧栏 + 两个只读接口。

**非目标**:语义检索捞历史、主题重要度留关键事实(理论篇三选法里本课量级滑窗+摘要够用);跨会话长期记忆、用户画像;checkpointer 不升级——仍 InMemorySaver(进程内),重启后的持久事实源是 MySQL(既有重灌机制),「checkpoint 落盘」按「checkpoint 保存完整历史」理解,不含 DB-backed checkpointer。

## 2. 决策记录(含方案取舍)

**D1 三层的账本在 checkpoint,DB 是锚点与事实源**(用户拍板)。
层切分的对象 = state.messages(checkpoint 完整历史,含工具往返);锚点是 DB messages.id。落库行为收紧:**ToolMessage 与带 tool_calls 的空正文 AIMessage 不再落 messages 表**,表里只有 user 原话与 assistant 终稿——「工具结果压根不落消息表,数条数看不见它涨」由此成立,触发必须看用量。工具结果只活在进程内 checkpoint(层 1 可见、层 2 压成一行标识、进梗概或消亡),重启后自然消失,assistant 终稿里已含其结论要点。
落库收紧的兼容面:mine_qa 本就排除 tool 帧;前端本来就不渲染 tool 帧;部分保存契约不变。

**D2 checkpoint↔DB 顺序对齐,不比内容**。
持久化种类( HumanMessage、无 tool_calls 且有正文的 AIMessage)在 checkpoint 序列与 DB 行序列里各自严格递增,按下标一一对应,唯一对齐;不比对文本(部分保存/崩溃场景文本会漂移)。对齐产出三段:

```figure
checkpoint 持久化种类:  H1 A1 │ H2 A2 │ H3 A3 H4 A4 │ H5(本轮)
DB 行(带 id):          H1 A1 │ H2 A2 │ H3 A3 ──────────  (无 4/5)
                        ├─匹配前缀──┤├─DB 超前尾─┤├cp 超前尾┤
                        按 cp 内容渲染      按 DB 行渲染   in-flight,永远原文
```

- 匹配前缀:内容取 checkpoint(含工具往返),id 取对应 DB 行——锚点切的就是这段;
- DB 超前尾(崩溃部分保存后 DB 多出整轮):内容取 DB 行;
- checkpoint 超前尾(本轮 Human + 在途 ReAct 消息):in-flight,不参与分层、永远原文。
老会话(ch02–06 数据)里的 role='tool' 行与 content 为 NULL 的 assistant 行在读取侧过滤,不参与对齐与分层。

> **勘误(2026-11-07,终审修复波)**:
> 1. **部分保存同步 checkpoint**:disconnect 路径落 MySQL 的 `[Human, AI(已流出文本)]` 现在同时经 `aupdate_state` 把同一条 AI(仅 AI,Human 已由 resolve_ctx 入 checkpoint)补进 checkpoint——两侧保持锁步。此前只写 DB 的形态会让 DB 抢先一步,下轮按下标配对整体错位,旧 partial 被当 DB 超前尾追加到本轮问题之后。
> 2. **持久化谓词与读取器同一条**:带 `tool_calls` 的 assistant 行(即便正文非空)**不再是持久化种类**,读取器(MySQL 的 `tool_calls IS NULL` / InMemory 同款条件)也剔除——ch02–06 落过的「tool_calls + 正文」老行两侧都不在场。此前读取器留着它而 `_is_persisted` 不认,重启重灌会重建为 `AI(tool_calls, 正文)`,条数错位、后续行串位。
> 3. 上文「按下标一一对应,唯一对齐」的成立前提是**两侧保持锁步**(D1 落库过滤与读取侧过滤互为镜像 + 部分保存两侧同写);脱离锁步时下标配对不具判别力(本就不比对内容),由前两条保证锁步,而非靠对齐算法自愈。

**D3 组装走图内新节点 `assemble_ctx`,START 后第一站**(START → assemble_ctx → resolve_ctx → …)。
产出三个整键覆盖的 state 键(无 reducer):`ctx_summary`(梗概投影全文)、`model_history`(层 2 半压 + 层 1 原文的消息列表)、`ctx_meta`(边界 id / 各层 tokens 估算 / 是否降级 / 是否触发摘要,观测用)。选图内节点而非服务层预算:两条流(stream_reply/resume)统一覆盖、「随 State 一路贯穿」字面成立、节点可独立单测(log_turn 注入 store 同款闭包模式);DB 访问经注入的 context store,InMemory 单测形态无 DB 也能跑(无锚点 = 全量层 1,行为退化但正确)。

**D4 锚点持久化**:降级在 assemble_ctx 内同步 UPDATE conversations(单行主键更新,微秒级);摘要完成由后台任务推进 `summary_upto_msg_id`。锚点只表达边界:`id ≤ summary_upto` 已进梗概(层 3,由摘要表渲染),`summary_upto < id ≤ layer1_from` 层 2(半压渲染),`id > layer1_from` 层 1(原文)。降级把 `layer1_from` 前移(整轮为粒度),绝不回移(不复活)。

**D5 摘要任务**:temperature=0 独立实例(resolve/intent/expand 同款装配模式);提示词契约见 §6;输入 = 待压批次的渲染文本(含工具结果要点)由 assemble_ctx 以参数传给任务(任务不接触 graph state);旧梗概全文作为背景附在提示词里「给模型看」,输出只关于新批次,绝不合并重写旧段——一个事实只经历一次有损压缩。完成 = INSERT conversation_summaries(seq = max+1)+ 重建 conversations.summary 投影(全部段落按 seq 拼接)+ 推进 summary_upto,单事务。单次外呼 `asyncio.wait_for(summary_timeout_seconds)`(新 Settings 键,默认 60.0,与 llm.py 客户端层 60s 双保险),超时/异常记 `summary fail` 并释放单飞——挂着不松会让层 2 永久超预算且每轮 skip。触发 = 层 2 渲染 tokens > 层 2 预算;单飞守卫(每会话至多一个在途任务,重复触发记 `summary skip`);进程重启丢任务无害(锚点未动,下次触发重来,自愈)。日志四态:`summary trigger / start / done(第N段,耗时) / skip / fail`,带覆盖边界。

**D6 拼装顺序**(agent 每一步,含 ReAct 步 2+):

```
[System(按路由取人设,纯净无变量块)]
[层 2 半压消息…][层 1 原文消息…]          ← model_history
[Human(用户当前这句)]
[Human(背景块:早期梗概投影 + 检索证据 + 订单数据 + 今天日期)]
[本轮在途 ReAct 消息:AI(tool_calls)→Tool→…]
```

证据块、订单数据块、日期从 system 挪进背景块(system 每轮字面稳定,前缀缓存不废;_evidence_block/_order_block 渲染逻辑原样复用,只换挂载点)。**背景块按需出现**:三路里无任何可注入内容(无梗概、无证据、无订单数据)就不加块——业务路裸 system 与现状同形;今天日期仅随订单数据出现(与现状一致),knowledge 路无证据轮同样无块。背景块 Human role,OpenAI 兼容上游接受连续 Human。层 2 渲染规则:用户原话一字不动;assistant 终稿只留前 60 字 +「……」;assistant(tool_calls) 渲染 `[客服调用工具 <name>]`;工具结果 ≤100 token 保留原文,超过渲染 `[工具结果约 N token 已省略]`——**渲染产物只含文本形态的 Human/AI 消息,tool_calls 与工具结果一律折进 assistant 侧文本行,model_history 里不出现 ToolMessage / tool_calls 对象**(协议洁癖:半压列表永不产生孤儿 Tool;工具类型对象只存在于层 1 原文)。

**D7 预算从窗口倒推**(全部 Settings 字段,无硬编码常量):

```
history_budget = model_context_window
  − max_output_tokens(输出预留)
  − max_user_input_tokens(当前句预留)
  − agent_max_steps × tool_result_max_tokens(本轮 ReAct 瞬时峰值)
  − system_reserve_tokens − rerank_top_k × evidence_item_reserve_tokens
  − summary_reserve_tokens − safety_margin_tokens
layer1_budget = int(history_budget × layer1_ratio)          # 0.7;int 截断
layer2_budget = int(history_budget × (1 − layer1_ratio))    # 双侧截断(勘误:曾写「取余数」;
                                                            # 验收钉死 3954+1695=5649≠5650,差 1 token 保守,无害)
```

默认常量 system=900 / evidence_item=230 / summary=900 / margin=1800。演示配置复算钉死为单测:
18000−2000−2000−3×1200−900−5×230−900−1800 = **5650**;`int(5650×0.7)` 因浮点截断 = **3954**,层 2 = 5650−3954 = **1695**。与验收 2 给的三个数逐字一致。
默认 `model_context_window=65536`(默认 steps=5 → history 50786 / 层 1 35550,常规 20 轮含工具往返 ≈23–30k 装得下,验收 3 靠它;验收 2 用 env 显式压到 18000;勘误:曾写 50586/35410,算术 slip)。前提:部署模型真实窗口 ≥ 65536 级——若上游实际窗口更小,此默认需随真实窗口下调,且验收 3「20 轮零降级」的成立前提随之重议(待用户确认窗口)。

**D8 LangChain trim_messages 的角色 = 层 1 滑窗兜底**。
锚点按整轮粒度切层,正常永远装得下;trim_messages(model_history 段, strategy="last", start_on="human", token_counter=共享估算器) 作为装配最后一道保险:start_on="human" 保证保留窗从 Human 起步,层 2/层 1 按 D2 合并后工具组内部有序,从 Human 边界裁切永不裁出孤儿 ToolMessage;不用 end_on(会把最新 assistant 终稿裁掉)。System 外置不参与 trim。裁完才打 model_ctx(打实际发出的)。Context7 已核 1.x API:`langchain_core.messages.utils.trim_messages`。

**D9 token 口径全链路唯一**:cl100k(项目既有口径)收敛到 `app/core/tokens.py` 一个估算器,预算计算 / 分层估算 / 触发判定 / trim_messages token_counter / 日志 tokens 估算全部走它;ch02 trimmer 的 `_default_counter` 迁来后 trimmer.py 整文件退役。启动自检时打印「实测 system prompt tokens vs 预留」作口径校准信息,实测超预留 WARN——改口径必须连预算一起复核,防止只改一边净效果反向。

**D10 日志落盘**:新增 `app/core/logsetup.py`,root logger 挂 RotatingFileHandler(log/app.log,10MB×5,utf-8,含时间/模块名)。Settings 新键 `log_file: str = ""`(空 = 仅 stdout,单测不写文件);.env 里 `LOG_FILE=log/app.log`。README 启动命令随之简化(不再需要 basicConfig 内联 hack)。
`model_ctx`(agent 调模型前打):`[ctx:model_ctx] thread=… route=… summary(<n>字)=<投影全文> window=<条数>条/<tokens>…` + 逐条 `#k 角色: 内容`(实际发出的全部消息);
`history_ctx`(resolve 节点打,每轮必打,闲聊/投诉/兜底轮也看得到):摘要行 + 滑窗逐条(即 resolve/intent prompt 里的历史段原文)。

**D11 工具结果入 state 前截断**:tools 节点合成 ToolMessage 时按 `tool_result_max_tokens` 截断(超长尾部替换为「…[截断]」)——ReAct 峰值才真正被 D7 公式封顶;checkpoint 里也不留巨型结果。suggest_actions 拦截回执不受影响。

**D12 超长用户输入入口拒绝**:超过 `max_user_input_tokens` → 400「消息过长,请拆开说」(在 routes_chat 入口拦,不截断——层 1 原文一字不压的前提是原话本来就有限度)。

**D13 RERANK_TOP_K 成为新配置**(默认 5):证据列表与证据块截到 top K(角标 n 不变语义,前端 sources 同源);faq_top_k=10 仍管召回条数,两键分工。

**D14 前端**:index.html 单文件内加会话侧栏——列表(新在前、首问预览截 50 字、已摘要徽标)、「新对话」按钮(仅清空当前视图开新 cid)、点条目 = 切换 conversationId + 拉取回载历史渲染 + 继续聊;接口失败静默降级(侧栏藏起/原聊天不受影响)。无框架,沿既有写法。

**D15 DDL 按文件头拆两份 apply**:`sql/ch07-ddl.sql`(conversations 加 summary + summary_upto_msg_id)与 `sql/ch07-layers.sql`(conversations 加 layer1_from_msg_id + 建 conversation_summaries)——现文件两段连在一起,拆开与头部注释「第一步,共两步」一致。ORM 与 Repository 同步:new 三个列映射 + ConversationSummaryORM + summaries repo。

**D16 只读接口**:`GET /api/conversations?user_id=`(items: id/preview=首问前 50 字/summarized=summary 非空/created_at/updated_at,updated_at desc);`GET /api/conversations/{id}/messages`(items: role/content/created_at,只含 user 与 content 非空 assistant——老数据 tool 行与空正文行天然排除)。挂载条件同 tickets/refunds(自建引擎生产形态);无鉴权,课程形态明示。

**D17 级联与日志文案钉死**(验收 2 grep 逐字):`层1 降级 {X}→{Y}`(X=旧 layer1_from,Y=新);`summary trigger 层2 约 {N} token > 预算 {M}`;`summary done 第{N}段 覆盖({from}..{upto}) 耗时{ms}ms`;`summary skip 会话已在摘要中`;`summary fail: …`;启动自检不足时 `上下文预算不足:滑窗 {history}<最小一轮 {need},历史将装不下一轮,请调大 MODEL_CONTEXT_WINDOW 或调小预留`。

**D18 退役**:trimmer.trim_history 与 HISTORY_TOKEN_BUDGET 退役;agent 节点改喂组装产物;服务层重灌种子改为**全量** store 历史(不再裁剪,checkpoint=完整历史,裁剪只发生在组装);孤儿消毒保留(防半轮残留),对象从「喂模型的列表」改为「组装前的 model_history + 在途段」。

## 3. 图拓扑与状态键

```figure
START ──► assemble_ctx ──► resolve_ctx ──► classify_intent ──(原 ch06 拓扑不变)──► … ──► log_turn ──► END
          读锚点/投影/摘要表    history_ctx 日志
          对齐·分层·降级        resolve/intent 的历史改吃
          触发后台摘要          ctx_summary + model_history 滑窗
          产 ctx_* 三键
```

新增 state 键(整键覆盖,无 reducer):`ctx_summary: str`、`model_history: list[BaseMessage]`、`ctx_meta: dict`。agent 组装 = `[System] + trim_messages(model_history) + [Human本轮] + [背景块] + 在途`;在途 = `turn_messages`(resolve 起累积,本轮 Human 与 ReAct 往返全在里面,天然免对齐)。State 二十键 → 二十三键,服务层 chat_input 补三键初值。

log_turn 落库过滤:turn_messages 里只落 HumanMessage 与「无 tool_calls 且正文非空」的 AIMessage,其余跳过(工具结果/空正文申请不落表,D1)。

## 4. assemble_ctx 节点内部(每轮执行序)

1. 经 context store 读:锚点二元组、summary 投影、messages 行(id,role,content)。
2. D2 三段对齐 checkpoint(state.messages)与 DB 行 → 匹配前缀 / DB 超前尾 / in-flight 起点。
3. 按锚点切层:层 3 = 投影文本;层 2 = (summary_upto, layer1_from] 按 D6 规则渲染;层 1 = (layer1_from, 对齐尾] 原文。
4. 降级:层 1 tokens > layer1_budget → 整轮批退(把 layer1_from 前移到「新层 1 首轮前一条」),直到 ≤ 预算或只剩本轮;UPDATE 锚点;`层1 降级 X→Y`。单轮自身超预算不硬退(预留兜着,不崩)。
5. 触发:层 2 tokens > layer2_budget 且无在途摘要 → asyncio.create_task(后台摘要,D5);`summary trigger …`。触发只看用量,不数条数。
6. 拼装三键入 state;InMemory 单测形态(无 context store)退化为:全量层 1、无层 2/3、不触发——行为正确性不依赖 DB。

## 5. 摘要提示词契约(评估集验证的对象)

评估集校准后定稿(Task 15:首跑 8/9 → 调规则 2/4 → 9/9):

```
你是电商客服的对话摘要器。把【待压缩对话】压缩成一段梗概,供客服后续轮次了解早期对话。

规则:
1. 只提炼事实与诉求:问过哪款商品、报过的订单号/手机号等关键要素、明确诉求、还没解决的问题
2. 对话里没出现的内容一个字不许编;寒暄闲聊一概不留,不要对对话内容作评价或说明
3. 旧梗概只是背景,输出不得复述、合并或改写它们,只覆盖新批次
4. 长度几十到两百字,一段成文;整批没有可提炼的事实时只输出「无」
```

输入 = 旧梗概(背景,可空)+ 批次渲染文本(用户:/客服:/工具行)。输出入表不加任何前后缀。

## 6. 模块布局

```
app/core/tokens.py            唯一估算器(自 trimmer 迁移)
app/core/logsetup.py          文件日志
app/services/context_budget.py 预算计算+自检(纯函数)
app/services/context_assembler.py 对齐/切层/渲染/降级判定(纯函数,输入 history+行+锚点+预算)
app/services/summarizer.py    提示词+后台任务体(单飞守卫)
app/repositories/conversation_summaries.py
app/graph/nodes/context.py    make_assemble_ctx(闭包注入 context store+settings+summarizer)
app/api/routes_conversations.py
sql/ch07-ddl.sql + sql/ch07-layers.sql(拆分现文件)
改造:config / models / state / builder / preprocess / agent / turn_log / graph_service / routes_chat / main / index.html / README / .env
退役:app/services/trimmer.py、HISTORY_TOKEN_BUDGET
```

测试:`test_context_budget`(演示配置复算 5650/3954/1695 + 预算不足报警)、`test_context_assembler`(对齐三段/切层/渲染规则/降级整轮批退/DB 超前尾)、`test_summarizer`(契约出参落表/锚点推进/投影重建/单飞 skip/失败留痕)、`test_graph_context`(节点集成:InMemory 退化形态、三键产出)、`test_routes_conversations`、既有 agent/service/api 测试随装配面更新。工具结果截断、超长输入 400、log_turn 过滤各有用例。

评估(工作要求 1 的「纯 Prompt 用评估集」):`evals/ch07_summary_cases.jsonl`(≥8 条带标注的合成会话批次:必含事实——订单号/手机号/诉求/未解决问题;禁现哨兵词——批次外的编造诱饵;寒暄应被丢弃;长度界)+ `evals/run_ch07_eval.py`(真模型 temperature=0 跑摘要器,确定性校验必含/禁现/长度,输出 PASS 率,数据错退出 2;`--summary-only` 收窄依赖,实现缺席打 SKIP 退出 0,沿 ch06 runner 形制)。

## 7. 验收映射

1. 连聊 20+ 轮不爆不崩 → 默认窗口实测(model_ctx 里 tokens 走势留档)。
2. 演示配置全链路 → env 压 18000/2000/2000/3/1200/5;grep 到 `层1 降级`、`summary trigger 层2 约 N token > 预算 1695`、`summary done 第1段`;末轮问「最开始那个订单后来怎么说」,答案命中梗概里的订单号与诉求;另验「只压窗口不压旋钮」→ 启动 `上下文预算不足`。
3. 默认窗口 20 轮零降级零摘要 → 日志无 `层1 降级`/`summary trigger`。
4. 摘要不阻塞 → trigger 轮的回复正常流出,done 时间戳晚于该轮回复;grep model_ctx / history_ctx 每轮可见摘要与滑窗。
5. 前端侧栏多开会话、切回完整回载、接着聊;侧栏接口拔掉不影响聊天。

## 8. 风险

- 对齐漂移(部分保存/中断弃单/崩溃组合):D2 顺序对齐 + DB 超前尾兜底,专项用例覆盖三场景。
- cl100k 对中文估偏差:全链路单一口径 + margin 1800 + 自检打印实测,验收 1/3 实测兜底。
- 后台任务异常:fail 留痕 + 锚点未动可重触发,不阻塞主流程。
- 连续 Human 消息对个别上游不友好:现用 DashScope 兼容层可接受;若验收时发现异常,退路是把背景块并进用户当前句同条消息(内容不变,顺序语义等价)——先按独立一条做。
- 老会话脏数据(tool 行/空正文行):读取侧过滤,不对齐不渲染。
```
