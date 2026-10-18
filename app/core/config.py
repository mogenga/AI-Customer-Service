# app/core/config.py
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL


class Settings(BaseSettings):
    """全局配置。字段名与 .env 的环境变量名大小写不敏感对应(LLM_BASE_URL → llm_base_url)。"""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_base_url: str
    llm_api_key: str
    llm_model: str
    history_token_budget: int = 3000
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

    # ── ch05:LangGraph 编排(主力 Agent 双停止条件)──
    agent_max_steps: int = 5        # agent 单轮工具调用步数上限:触顶不再 bind_tools 强制收敛
    agent_max_tokens: int = 20000   # agent 单轮 token 消耗上限:触顶同上(防跑飞烧钱)

    # ── ch06:分流器(意图识别 / 指代消解 / Query 扩写 / 售后子流程)──
    intent_small_model: str = ""            # 小模型名;空 = 只用大模型,非空则低置信升级大模型重判
    intent_escalation_threshold: float = 0.6  # 小模型置信度达到该值才采用,否则升级大模型
    after_sales_max_queries: int = 4        # Query 扩写上限(条/轮)
    preprocess_timeout_seconds: float = 15.0  # 指代消解/意图识别的单次 LLM 超时预算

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
