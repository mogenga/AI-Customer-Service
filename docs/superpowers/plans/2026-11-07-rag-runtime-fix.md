# RAG 运行态修复计划(改写超时降级 + 索引漂移不落池)

- **日期**:2026-11-07
- **背景**:现场诊断(只读)确认三件事:①MySQL `knowledge_chunks` 被集成测试清空后只剩 5 条夹具,而 Milvus 仍是 43 条真实向量,知识路检索全部 0 证据;②`query_faq` 的改写 LLM 无独立超时,吃掉 20s 工具预算后整段检索被取消(02:04–02:17 六次 `>20.0s`),违背「改写是增益不是闸门」;③「Milvus 有候选、MySQL 全缺行」被当成「检索零召回」落池,把索引漂移伪装成知识缺口。
- **范围**:两处代码修复 + 评估前置防漂移守卫 + 现场恢复与快跑验证。**不做**:评估集扩量、售后多查询路径评估、`rerank_top_k=5` 与评估 K=10 的口径统一(留待后续章节)。

## Global Constraints(逐条约束所有任务)

1. **只改本任务清单内的文件**。用户工作区里 `.gitignore` 有一条未提交改动(`面试/`),任何任务都不得 `git add` 它,不得清理工作区。
2. **TDD 必须留 RED→GREEN 证据**:先写失败测试跑红,再实现转绿;报告里写明命令与关键输出。
3. **不跑集成测试**(`-m integration`,会清空 MySQL 知识表、污染现场)。单测命令一律 `-m "not integration"`,且必须 `NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8` 前缀。
4. **降级契约不破**:检索工具绝不向图抛异常;新分支只改变「空证据的归因与落池与否」,不改变命中路径的检索/重排/闸语义。
5. 两条 hint 常量与 `_HINT_GATE` 的既有契约不动;新增的漂移 hint **不得包含**「一般规则」与「【无法回答】」标记(自评闸只看回答首部,但保持文案纪律)。
6. 文案/常量改动必须同步测试里的逐字钉;`.env.example` 新增配置键必须有注释说明。
7. 提交只包含本任务文件,提交信息 `fix(rag): ...`,末尾带 `Co-Authored-By: Claude Code <noreply@anthropic.com>`。
8. 测试输出必须干净(无新警告噪音);每个任务结束跑一次 `uv run pytest -m "not integration" -q` 确认零回归。

## 现状事实(实现者可直接依赖)

- `app/core/config.py` 的 ch04 段有 `faq_tool_timeout_seconds: float = 20.0`;ch07 段有 `rerank_top_k: int = Field(5, ge=1)`。
- `app/knowledge/query_rewrite.py::rewrite_query(llm, query)` 内部 `except Exception` 降级为 `(query, [])`;`asyncio.CancelledError` 是 `BaseException`,外层 `wait_for` 取消会直接穿透,降级分支不会执行——这就是超时后整段检索死掉的根因。
- `app/tools/knowledge.py::query_faq`:`cand`(Milvus 候选)→ `KnowledgeChunkRepo.get_by_ids` → `texts_by_id` → `retrieve_with_rerank`;候选全缺行时 `ranked=[]` → `_gate_reason` 返回「检索零召回」→ `_pool` 落池。
- `app/tools/after_sales.py::after_sales_retrieve` 同构(候选并集 → 回查 → 重排);同样把「全缺行」当零召回。
- `app/graph/nodes/retrieval.py::retrieve_knowledge` 与 `after_sales_retrieve` 节点:`evidence_pooled = hint == _HINT_GATE`,只有这一源会发 `low_conf` 帧,所以**新 hint 自动不落池、不发帧,节点无需改逻辑**。
- `evals/run_rag_eval.py::main`:先 `ensure_collection`,再 `_count_chunks`,再跑检索段;产物原子写 `data/rag_eval.json`。
- 测试夹具:`tests/test_tools_knowledge.py` 的 `FakeStack/FakeStore/FakeRewriter/FakeSink/_patch_repo`;`tests/test_tools_after_sales.py` 的 `QueryStore/QueryReranker/FakeSink`;`tests/test_graph_retrieval.py` 的 `make_fake_query_faq`;`tests/test_query_rewrite.py` 的 fake LLM 风格。

---

## Task 1:改写 LLM 独立超时,超时降级为原话继续检索

### 文件与改动

1. `app/core/config.py`(ch04 段,`faq_tool_timeout_seconds` 之后):
   ```python
   rewrite_timeout_seconds: float = 8.0    # query_faq 改写 LLM 单次超时:到点降级为原话继续检索;
                                           # 必须显著小于 faq_tool_timeout_seconds(20s),给 embed+hybrid+rerank 留足
   ```
2. `app/knowledge/query_rewrite.py`:
   - `import asyncio`;
   - 签名改 `async def rewrite_query(llm, query: str, *, timeout: float | None = None) -> RewriteResult:`;
   - 调用处改为:有 timeout 时 `msg = await asyncio.wait_for(llm.ainvoke([...]), timeout)`,否则原样;
   - docstring 补一句:超时由 `asyncio.TimeoutError` 走既有 `except Exception` 降级,绝不挡检索;
   - `except Exception` 分支不变。
3. `app/tools/knowledge.py`:`rewrite_query(rewriter_, keyword, timeout=settings.rewrite_timeout_seconds)`,注释说明「改写超时/异常降级为原话,检索照常」。
4. `.env.example` ch04 段(`FAQ_TOOL_TIMEOUT_SECONDS` 附近)加:
   ```
   # REWRITE_TIMEOUT_SECONDS=8  # 改写 LLM 单次超时:到点降级为原话继续检索(须远小于 FAQ_TOOL_TIMEOUT_SECONDS)
   ```

### 测试(TDD,先红后绿)

1. `tests/test_query_rewrite.py`:
   - `test_rewrite_timeout_degrades_to_original`:fake LLM `ainvoke` `await asyncio.sleep(1)`,`rewrite_query(llm, "原话", timeout=0.05)` → 返回 `RewriteResult("原话", [])`,耗时 < 0.5s;
   - `test_rewrite_without_timeout_still_works`:timeout 缺省行为不变(现有正常用例已覆盖,补一条显式 None 断言即可)。
2. `tests/test_tools_knowledge.py`:
   - 新增 `SlowRewriter`(await sleep(1),返回正常 JSON);
   - `test_rewrite_timeout_degrades_and_retrieval_continues`:settings `rewrite_timeout_seconds=0.05`,store 候选 `[(11, 0.05)]`,repo 有行 11,reranker 返回 `[(0, 0.9)]` → `results` 非空、`embedder.texts == [["邮费多少钱"]]`(原话驱动 dense)、`sink.calls == []`、总耗时 < 1s。
3. `tests/test_config.py`:
   - `test_rewrite_timeout_default_and_env_example`:默认 8.0;`.env.example` 含 `REWRITE_TIMEOUT_SECONDS`。

### 验收

- 目标测试红→绿;`uv run pytest -m "not integration" -q` 零回归;
- 新增测试不依赖真外呼(全 fake,不出网)。

---

## Task 2:索引漂移独立归因——不落池、不伪装成零召回;评估前置防漂移守卫

### 文件与改动

1. `app/tools/knowledge.py`:
   - 新常量(与两条 hint 并列):
     ```python
     _HINT_DRIFT = "知识库索引异常,请告知用户暂时无法回答并建议稍后重试或转人工,不要编造"
     ```
   - `query_faq` 在 `rows = await KnowledgeChunkRepo(session).get_by_ids(...)` 之后、建 `texts_by_id` 之前:
     ```python
     if cand and not rows:   # Milvus 有候选、MySQL 全缺行 = 两库漂移,不是知识缺口
         logger.error("[query_faq] 索引漂移:Milvus 候选 %d 条,MySQL 回查 0 行;"
                      "请跑 build_knowledge --rebuild", len(cand))
         return json.dumps({"results": [], "hint": _HINT_DRIFT}, ensure_ascii=False)
     ```
   - 需 `import logging` 与模块级 `logger = logging.getLogger(__name__)`(若尚无)。
   - 模块 docstring 闸段落补一条:漂移不落池。
2. `app/tools/after_sales.py`:同样的守卫(`if candidate_ids and not rows:`),`_HINT_DRIFT` 从 `app.tools.knowledge` 导入;日志前缀 `[after_sales_retrieve]`;docstring 同步。
3. `evals/run_rag_eval.py`:
   - 新纯函数:
     ```python
     def drift_error(milvus_count: int, mysql_chunks: int) -> str | None:
         """两库漂移判定:Milvus 多于 MySQL(孤儿向量)或 Milvus 为空而 MySQL 有行
         (一条都没向量化)时,评估不可信;MySQL 少量多于 Milvus(pending)是正常态。"""
         if milvus_count > mysql_chunks:
             return f"Milvus {milvus_count} 条 > MySQL {mysql_chunks} 条"
         if milvus_count == 0 and mysql_chunks > 0:
             return f"Milvus 0 条 < MySQL {mysql_chunks} 条(未向量化)"
         return None
     ```
   - `main()` 在 `chunk_count = await _count_chunks(...)` 之后:
     ```python
     milvus_count = await store.count()
     drift = drift_error(milvus_count, chunk_count)
     if drift:
         print(f"[fatal] 索引漂移({drift}),评估会产出垃圾数字;"
               "先跑 uv run python -m app.jobs.build_knowledge --rebuild", flush=True)
         return 1   # 不写产物
     ```
     并在 `meta` 里加 `"milvus_count": milvus_count`(产物可追溯)。
   - 模块 docstring 的「跑法」段落补一句:漂移时 exit 1 且不写产物。

### 测试(TDD,先红后绿)

1. `tests/test_tools_knowledge.py`:
   - 改写 `test_candidates_all_missing_in_mysql_pools_as_zero_recall` → `test_drift_does_not_pool`:
     断言 `results==[]`、`hint==HINT_DRIFT`、`sink.calls==[]`、`reranker.calls==[]`、`caplog` 含 `ERROR` 与「索引漂移」;
   - `test_zero_recall_also_pools`(真零候选)保持原断言不变(守行为边界);
   - `test_drift_hint_is_distinct`:三条 hint 两两不等,`_HINT_DRIFT` 不含「一般规则」「【无法回答】」。
2. `tests/test_tools_after_sales.py`:同款改写(store 有候选、repo 全缺行 → drift hint、不落池、不重排)。
3. `tests/test_graph_retrieval.py`:
   - `test_drift_hint_does_not_mark_pooled`:fake query_faq 返回 `{"results": [], "hint": _HINT_DRIFT}` → `evidence_pooled=False`、不发 sources。
4. `tests/test_rag_eval_generation.py`(或该文件同目录新增一小节):
   - `test_drift_error_cases`:参数化 `(milvus, mysql) -> 期望`:(43,43)→None、
     (43,5)→非空、(0,43)→非空(一条都没向量化)、(10,43)→None(pending 属正常)、
     (5,5)→None、(0,0)→None。

### 验收

- 目标测试红→绿;全量非集成零回归;
- 命中路径(有行)测试全部原样通过,未被漂移守卫短路。

---

## Task 3(控制器执行,不派实现子代理):现场恢复 + 快跑验证

1. 备份现有全量产物 `data/rag_eval.json`(到 SDD workspace),记录 sha256;
2. `NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run python -m app.jobs.build_knowledge --rebuild` → 期望 MySQL 43 / Milvus 43;
3. 只读探针:真 `query_faq`(fake rewriter)对「退货政策是什么」「邮费是多少」「MH-LP100 猫砂盆多少钱」各返回非空证据;
4. `NO_PROXY='*' no_proxy='*' PYTHONIOENCODING=utf-8 uv run python evals/run_rag_eval.py --skip-gen` → exit 0;记录四策略 MRR/Recall 与证据覆盖度;
5. 还原备份的全量产物(避免半份覆盖旧全量),报告快跑数字;
6. 汇总两点已知口径:评估 K=10 与生产 `RERANK_TOP_K=5` 不一致;售后多查询路径评估 0 覆盖——均记为后续章节挂账,不在本计划处理。
