# app/core/config.py
from functools import lru_cache

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL


class Settings(BaseSettings):
    """全局配置。字段名与 .env 的环境变量名大小写不敏感对应(LLM_BASE_URL → llm_base_url)。"""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_base_url: str
    llm_api_key: str
    llm_model: str
    llm_temperature: float = 0.7

    # ── ch02:数据库与工具 ──
    db_host: str = "127.0.0.1"
    db_port: int = 3307          # 3306 被本机 MySQL 服务占用,Docker 映射 3307
    db_user: str = "root"
    db_password: str = "cs_root_2026"
    db_name: str = "ai_customer_service"
    db_driver: str = "asyncmy"   # asyncmy 装不上时 .env 改 aiomysql,代码不动
    tool_timeout_seconds: float = 5.0
    tool_max_retries: int = 2
    tool_retry_delay_seconds: float = 0.3

    # ── ch03:向量检索 ──
    embed_base_url: str = "https://api.siliconflow.cn/v1"
    embed_api_key: str = ""          # 在线路径必填,缺 key 时建库/检索会在调 API 处失败
    embed_model: str = "BAAI/bge-m3"
    embed_dim: int = 1024
    milvus_uri: str = "http://127.0.0.1:19530"
    milvus_collection: str = "knowledge"
    chunk_max_chars: int = 500       # 单块上限(字)
    chunk_overlap_chars: int = 80    # 相邻块重叠(字)
    embed_batch_size: int = 64       # Phase B 每批向量化条数
    faq_top_k: int = 10              # query_faq 召回条数(ch04 起带引用角标,Top-10)
    mine_batch_sessions: int = 20    # 挖矿每批会话数

    # ── ch04:混合检索与重排 ──
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_refusal_threshold: float = 0.11  # 检索闸阈值(T20 校准):50 题生产路径 top1 分布——可答桶最低 0.146,
                                            # 库外明显无检索簇 ≤0.075,取中点;仅抓「明显空检索」,语义级库外靠自检闸
    judge_model: str = ""                   # 评估裁判模型;空 → 取 llm_model
    hybrid_candidates: int = 50             # hybrid 两路各召回条数
    faq_tool_timeout_seconds: float = 20.0  # query_faq 单独超时预算:含改写 LLM+embed+hybrid+rerank 多外呼,通用 5s 撑不住且重试 ×3
    rewrite_timeout_seconds: float = 8.0    # query_faq 改写 LLM 单次超时:到点降级为原话继续检索;
                                            # 必须显著小于 faq_tool_timeout_seconds(20s),给 embed+hybrid+rerank 留足

    # ── ch05:LangGraph 编排(主力 Agent 双停止条件)──
    # 环境变量两名并存:Settings 字段名生成 AGENT_MAX_STEPS,ch07 验收命令原文用
    # MAX_AGENT_STEPS——两名都认(别名,同时存在时字段名派生名优先),避免写错名时预算静默缩水
    agent_max_steps: int = Field(5, validation_alias=AliasChoices(
        "AGENT_MAX_STEPS", "MAX_AGENT_STEPS"))  # agent 单轮工具调用步数上限:触顶不再 bind_tools 强制收敛
    agent_max_tokens: int = 20000   # agent 单轮 token 消耗上限:触顶同上(防跑飞烧钱)

    # ── ch06:分流器(意图识别 / 指代消解 / Query 扩写 / 售后子流程)──
    intent_small_model: str = ""            # 小模型名;空 = 只用大模型,非空则低置信升级大模型重判
    intent_escalation_threshold: float = 0.6  # 小模型置信度达到该值才采用,否则升级大模型
    after_sales_max_queries: int = 4        # Query 扩写上限(条/轮)
    preprocess_timeout_seconds: float = 15.0  # 指代消解/意图识别的单次 LLM 超时预算

    # ── ch07:会话上下文管理(预算从窗口倒推,spec D7)──
    model_context_window: int = 65536        # 部署模型上下文窗口:预算公式起点;真实窗口更小须随之下调
    max_output_tokens: int = 2000            # 输出预留:给本轮回复留的 token
    max_user_input_tokens: int = 2000        # 当前句预留;超过入口 400 拒绝(D12),层 1 原话一字不压的前提
    tool_result_max_tokens: int = 1200       # 工具结果入 state 前截断阈值(D11),×agent_max_steps 封 ReAct 峰值
    rerank_top_k: int = Field(5, ge=1)       # 证据截到 top K(D13);faq_top_k 仍管召回条数,两键分工
    layer1_ratio: float = 0.7                # 层 1 占 history_budget 的比例,余数归层 2
    system_reserve_tokens: int = 900         # system prompt 预留;启动自检打印实测值校准口径(D9)
    evidence_item_reserve_tokens: int = 230  # 单条证据预留,×rerank_top_k 计入
    summary_reserve_tokens: int = 900        # 梗概投影预留
    safety_margin_tokens: int = 1800         # 安全余量:cl100k 对中文估算偏差的兜底
    summary_timeout_seconds: float = 60.0    # 摘要单次外呼超时(asyncio.wait_for),与 llm.py 客户端层 60s 双保险
    log_file: str = ""                       # 日志落盘路径;空 = 仅 stdout(单测不写文件)

    # ── ch08:工具系统与 MCP ──
    mcp_logistics_url: str = "http://127.0.0.1:8765/mcp"       # 物流 MCP Server(Streamable HTTP)
    mcp_after_sales_url: str = "http://127.0.0.1:8766/mcp"     # 售后 MCP Server(Streamable HTTP)
    mcp_tool_list_timeout_seconds: float = 5.0                 # 清单刷新预算:超时按刷新失败处理
    mcp_call_timeout_seconds: float = 10.0                     # MCP 工具调用超时;内置沿用 tool_timeout_seconds

    # ── ch09:可观测性与数据飞轮 ──
    # 图级证据置信闸(confidence_gate)阈值:compute_evidence_confidence 总分的放行线。
    # 2026-11-12 由 evals/_calibrate_evidence_confidence.py 在 ch04 评估集(扩 D_oob_hard 后
    # 75 题)上校准,产物 data/evidence_confidence_calibration.json:推荐 τ=0.47 但未达标
    # (库外误放 5/15=0.333 > 0.10、可答误拒 9/40=0.225 > 0.02),两条验收目标互斥——
    # 可答最低分 0.102 低于库外最高分 0.790,该一维信号无可分阈值。故维持 0.5 占位,
    # 待引入更强的证据充分性信号后重校准。
    evidence_confidence_threshold: float = 0.5
    flywheel_model: str = ""                 # 飞轮标准化/查重模型;空 → 取 llm_model(spec D13)
    # ch10 主题分类器推理服务地址(旁路:实时对话主链路不调用它;验收面板的试分类经此代理)
    classifier_url: str = "http://127.0.0.1:8110"
    # Langfuse 自部署观测(T10):三键齐才启用,空 key 一律 disabled(不构造、不挂回调、不 import)
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_base_url: str = "http://localhost:3000"
    # 评估趋势定时器(T12):小时;0 = 关闭(默认关,不建后台任务)。>0 且生产形态时
    # lifespan 起一个循环任务,按间隔经 JobRunner 触发 eval-trend(全局串行,忙则跳过)
    eval_interval_hours: float = 0.0

    @property
    def db_url(self) -> URL:
        # URL.create 而非字符串拼接:密码含 @ / : 等特殊字符时不会被截断错位
        return URL.create(
            drivername=f"mysql+{self.db_driver}",
            username=self.db_user,
            password=self.db_password,
            host=self.db_host,
            port=self.db_port,
            database=self.db_name,
            query={"charset": "utf8mb4"},
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
