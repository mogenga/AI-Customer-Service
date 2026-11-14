# app/main.py
"""应用装配。DB 是会话历史的事实源(ch02);测试经 create_app 注入假模型/假存储;生产入口 `uvicorn app.main:app`。

用 PEP 562 的模块 __getattr__ 延迟创建 `app`:import app.main 不触发配置加载,
单测在无 .env 环境也能收集运行;只有真正启动服务时才读 .env 并 fail-fast。

装配规则(注入面,单测 hermetic 的关键):
- store 注入 → 全程不碰 DB:不建引擎,lifespan 也不 ping(InMemory 存储的单测零 DB 依赖);
  图照常 compile——build_graph 组装零外呼(模型/工具全闭包懒构造),checkpointer 缺省
  InMemorySaver(ch05 起图是 /api/chat 唯一编排)
- store 缺省(生产)→ 建 engine + MysqlSessionStore,并在 lifespan 里 `SELECT 1` 探活:
  DB 连不上启动即拒,而不是让第一个请求吃 503
- session_factory 注入而 store 缺省 → 用注入工厂建 MysqlSessionStore(引擎仍由本函数建,仍 ping)
- toolkit_builder 注入 → 覆盖默认工具包(单测假工具);缺省时生产形态
  make_toolkit_builder(session_factory, settings, low_conf_sink, mcp_source=...,
  plugin_runtime=...)(内置插件清单 + 每轮 query_faq),InMemory 形态空 Toolkit 退回纯文本
  行为。GraphChatService 以 (conversation_id, 用户原话) 两个位置参调用 toolkit_builder
  ——ch08 起 builder 是协程(工具清单含 MCP 每轮现拉),注入实现也必须是 async。
  low_conf_sink 同款规则:仅生产形态构造(检索闸 + 自评闸共用落池通道,经 Toolkit 流进图)
- ch09 飞轮(ch09 装配位):生产形态先建一份 FlywheelProcessor(session_factory, 低温模型,
  settings),再建 low_conf_sink 并把 on_new 绑到它的 on_new——落池即后台触发;
  处理器构造零外呼(模型对象只建不用),同一实例挂 app.state.flywheel 供诊断,
  并作为 `flywheel=` 注入 build_default_registry(flywheel-process 作业复用同实例与单飞锁)。
  InMemory 单测形态 flywheel 与 sink 皆 None(既不落池也不建处理器,既有行为不变);
  ch09 点踩接口(/api/feedback)同生产分支挂载,on_new 绑同一处理器的 on_new,
  回捞用服务层同一张编译图的 aget_state
- ch08 生产形态构造一份 AppPluginRuntime(settings, session_factory) 与
  MCPToolSource(settings)(物流/售后两 Server 的清单源),原样喂给 make_toolkit_builder
  ——运行时只此一份(builder 内不再自建启动快照),同时挂 app.state.plugin_runtime /
  app.state.mcp_source 供诊断;MCPToolSource 构造零外呼(客户端对象,首次 specs() 才连)。
  mcp_source 可显式注入(测试 fake);InMemory 单测形态(或注入 toolkit_builder)两者
  None——不建运行时/清单源,显式注入的 mcp_source 也不接(要真工具请显式注入 builder)
- 意图模型(ch05 图内意图识别与主力 Agent 分模型):缺省链 intent_model → chat_model →
  get_chat_model(settings, temperature=0)——生产不注入取低温独立实例(与提取链 §5.3
  同款思路);测试只注入 chat_model 时两角色共用同一 fake(scripted 按拓扑次序消费:
  意图 JSON → 回复,先例 test_graph_builder::test_intent_llm_defaults_to_llm);要单独
  控制意图路(钉 502/中途断流)再显式注入 intent_model
- ch06 预处理三模型(指代消解 resolve_model / 意图小模型 intent_small_model / 查询扩写
  expand_model):显式注入优先;未注入且注入了 chat_model(单测形态)→ None 传给
  build_graph(消解透传/不升级/不扩写——与「注入 chat_model 即单测」的既有约定同形,
  单测不显式注入也不会真外呼);未注入且 chat_model 也是 None(生产)→ 各建
  temperature=0 独立实例。intent_small_llm 生产形态还看 settings.intent_small_model
  非空才以该模型名构造(空 = 只用大模型,不建多余客户端;非空时绝不能落回大模型名,
  否则每轮双份大模型调用)

组合语义:store 注入时以 store 为准(不建引擎、不 ping),且默认工具包为空——
make_toolkit_builder 的检索闸落池要 DB 通道;注入 store 又要真工具,请同时显式注入
toolkit_builder(async)。仅注入 session_factory 时 store 缺省,会另建引擎——lifespan 探的
是这个新引擎,而非注入 factory 所绑的那个(该路径当前无调用方,仅留作扩展)。
job_runner 的组合语义(设计决定):显式注入 → 无论引擎形态都挂 /api/jobs(单测可在
InMemory 形态打 API);缺省时仅生产形态(自建引擎)构造
JobRunner(build_default_registry(session_factory, settings, flywheel=flywheel))(七个作业:
四个 kb + eval-rag + ch09 飞轮兜底 + ch09 T12 的 eval-trend;懒构造依赖,装配期零外呼),
InMemory 单测形态不挂。飞轮作业用注入的同一份处理器实例(spec D12 单例),runner 同时挂
app.state.jobs。评估趋势定时器(ch09 T12)只在生产形态且 settings.eval_interval_hours > 0
(默认 0 = 关)时由 lifespan 起一个循环任务:按间隔经同一 runner 触发 eval-trend,
JobBusyError 记 INFO 跳过,任务挂 app.state.eval_timer 并在关停时取消。

ch07 上下文管理装配:
- 首行 setup_logging(settings.log_file):LOG_FILE 非空即给 root 挂轮转文件
  handler(log/app.log,10MB×5);单测 log_file="" 时 no-op,不落盘(D10)
- 生产形态(自建引擎)构造 ctx_store = MysqlContextStore(session_factory) 与
  summarizer = Summarizer(get_chat_model(settings, temperature=0), ctx_store,
  settings)——摘要模型 temperature=0 独立实例(与 resolve/intent/expand 同款);
  Summarizer 必须 ONE instance 逐轮共享:单飞守卫是实例内状态,多实例会让同会话
  并发摘要叠写。InMemory 单测形态两者 None → build_graph 缺省(全量层 1、不触发
  摘要,行为退化但正确,spec §4-6)。两者同时挂 app.state.ctx_store/.summarizer
  供诊断/探针
- 启动自检(D7/D17):装配期打 `[ctx:budget] {budget_report}` INFO 作口径校准;
  is_insufficient 时再打 insufficiency_message ERROR——历史连一轮用户原话都装不下
- 注入语义不变:注入 store 仍全程不碰 DB;注入 chat_model 的单测形态不真外呼,
  且 Summarizer 只在引擎分支构造,测试形态永不建它
- ch09 观测(装配首段):`build_langfuse(settings)` 三配置齐才构造 client 与 run_inline
  handler,handler 作为 callbacks 传给 build_graph 编译时挂一次;不齐皆 None——不 import
  langfuse、不挂回调。lifespan 收尾 `shutdown_langfuse(client)`(flush + shutdown,异常
  只 WARN,可观测不拦关停)
"""
import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.api.routes_chat import create_chat_router
from app.api.routes_classifier import create_classifier_router
from app.api.routes_conversations import create_conversations_router
from app.api.routes_extract import create_extract_router
from app.api.routes_feedback import create_feedback_router
from app.api.routes_jobs import create_jobs_router
from app.api.routes_kb import create_kb_router
from app.api.routes_rag_eval import create_rag_eval_router
from app.api.routes_refunds import create_refunds_router
from app.api.routes_review import create_review_router
from app.api.routes_tickets import create_tickets_router
from app.api.routes_topics import create_topics_router
from app.core.config import Settings, get_settings
from app.core.jobs import JobRunner, build_default_registry
from app.core.llm import get_chat_model
from app.core.logsetup import setup_logging
from app.core.observability import build_langfuse, shutdown_langfuse
from app.core.tokens import count_tokens
from app.db.engine import create_db_engine, create_session_factory
from app.graph.builder import build_graph
from app.graph.prompts import (
    AGENT_AFTER_SALES_SYSTEM_PROMPT,
    AGENT_BUSINESS_SYSTEM_PROMPT,
    AGENT_KNOWLEDGE_SYSTEM_PROMPT,
)
from app.graph.state import Toolkit
from app.jobs.eval_trend import run_eval_trend_timer
from app.services.context_budget import budget_report, insufficiency_message, is_insufficient
from app.services.context_store_mysql import MysqlContextStore
from app.services.extraction_service import ExtractionService
from app.services.flywheel import FlywheelProcessor
from app.services.graph_service import GraphChatService
from app.services.low_confidence_sink import make_low_conf_sink
from app.services.session_store import SessionStore
from app.services.session_store_mysql import MysqlSessionStore
from app.services.summarizer import Summarizer
from app.tools import make_toolkit_builder
from app.tools.audit import ToolAuditRepo
from app.tools.mcp_client import MCPToolSource
from app.tools.runtime import AppPluginRuntime

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    chat_model: BaseChatModel | None = None,
    extraction_runnable: Runnable | None = None,
    store: SessionStore | None = None,       # 注入则跳过 DB(单测 hermetic)
    session_factory: async_sessionmaker[AsyncSession] | None = None,  # 注入则用之;与 store 同缺省才建引擎
    # 注入则覆盖默认工具包(单测假工具);签名同 GraphChatService 调用形态 (conversation_id, 用户原话),
    # ch08 起为协程
    toolkit_builder: Callable[[str, str], Awaitable[Toolkit]] | None = None,
    job_runner: JobRunner | None = None,  # 注入则无论引擎形态都挂 /api/jobs(测试 fake registry)
    *,
    # 意图识别模型,缺省链见模块 docstring:生产缺省取 temperature=0 独立实例
    intent_model: BaseChatModel | None = None,
    # ch06 预处理/扩写模型(消解/意图小模型/查询扩写),注入语义见模块 docstring
    resolve_model: BaseChatModel | None = None,
    intent_small_model: BaseChatModel | None = None,
    expand_model: BaseChatModel | None = None,
    # ch08 MCP 清单源(物流/售后两 Server);缺省生产形态自建,测试注入 fake
    mcp_source: MCPToolSource | None = None,
):
    settings = settings or get_settings()
    # ch07 D10 首行:文件日志就位(空串 no-op,单测不落盘);须在一切 logger 调用前
    setup_logging(settings.log_file)
    llm = chat_model or get_chat_model(settings)

    # ch06 预处理三模型(控制器裁定,缺省链见模块 docstring):显式注入 > 单测形态
    # (chat_model 已注入)给 None(build_graph 缺省 = 透传/不升级/不扩写)> 生产形态
    # temperature=0 实例
    if resolve_model is not None:
        resolve_llm = resolve_model
    elif chat_model is not None:
        resolve_llm = None
    else:
        resolve_llm = get_chat_model(settings, temperature=0)
    if expand_model is not None:
        expand_llm = expand_model
    elif chat_model is not None:
        expand_llm = None
    else:
        expand_llm = get_chat_model(settings, temperature=0)
    if intent_small_model is not None:
        intent_small_llm = intent_small_model
    elif chat_model is not None:
        intent_small_llm = None
    else:
        intent_small_llm = (get_chat_model(settings, temperature=0,
                                           model=settings.intent_small_model)
                            if settings.intent_small_model else None)

    # ch07 上下文装配:生产形态 ctx_store + 单例 summarizer(见模块 docstring);
    # InMemory 单测形态两者 None(图退化:全量层 1、不触发摘要,行为正确性不依赖 DB)
    ctx_store = None
    summarizer = None

    # DB 事实源:store 注入(单测)则不建引擎,lifespan 是否 ping 也随引擎而定
    engine = None if store is not None else create_db_engine(settings)
    if engine is not None:
        session_factory = session_factory or create_session_factory(engine)
        store = MysqlSessionStore(session_factory)
        # 上下文仓储与检索闸/自评闸共用同一 session_factory;摘要模型 temperature=0
        # 独立实例(与 resolve/intent/expand 同款);Summarizer ONE instance 逐轮共享
        # ——单飞守卫是实例内状态,多实例会让同会话并发摘要叠写
        ctx_store = MysqlContextStore(session_factory)
        summarizer = Summarizer(get_chat_model(settings, temperature=0), ctx_store, settings)

    # ch04 拒答双闸共用的落池通道:生产形态(自建引擎)构造,经 Toolkit 同时喂检索闸
    # (query_faq 工具内)与自评闸(agent 节点);InMemory 单测形态 None(不落池,ch01 行为)
    # ch09 飞轮:生产形态先建处理器、再建 sink 并把 on_new 绑上去(落池即后台触发);
    # 处理器构造零外呼(模型对象只建不用),sink 的 on_new 引用同一处理器实例,
    # 该实例同时挂 app.state.flywheel 供诊断。InMemory 单测形态两者 None(不落池、不建处理器)
    flywheel = None
    low_conf_sink = None
    if engine is not None:
        flywheel = FlywheelProcessor(
            session_factory,
            get_chat_model(settings, temperature=0, model=settings.flywheel_model or None),
            settings)
        low_conf_sink = make_low_conf_sink(session_factory, on_new=flywheel.on_new)

    # ch08 生产形态只建一份插件运行时与 MCP 清单源:bundle 原样喂给 builder(闭包内不再
    # 自建启动快照),同时挂 app.state 供诊断。MCPToolSource 构造零外呼(客户端对象,
    # 首次 specs() 才连 Server)。InMemory 单测形态两者 None(空 Toolkit,无 DB/Server 通道)
    plugin_runtime = None
    wired_mcp_source = None
    if toolkit_builder is None:
        if engine is not None:
            # 默认工具包:生产形态 make_toolkit_builder 插件清单 + 每轮 query_faq + MCP 清单
            plugin_runtime = AppPluginRuntime(settings, session_factory)
            wired_mcp_source = mcp_source if mcp_source is not None else MCPToolSource(settings)
            toolkit_builder = make_toolkit_builder(session_factory, settings, low_conf_sink,
                                                   mcp_source=wired_mcp_source,
                                                   plugin_runtime=plugin_runtime)
        else:
            # 注入 store(可能是 InMemory 的 c- 前缀 id)时一律空 Toolkit,退回纯文本
            # 行为——要真工具请显式注入 toolkit_builder
            async def _empty_toolkit(cid: str, msg: str) -> Toolkit:
                return Toolkit([], None, None)
            toolkit_builder = _empty_toolkit

    # ch09 T10 观测:三配置齐才构造 client + run_inline handler(显式传参,不读 os.environ);
    # 不齐则皆 None——不 import langfuse、不挂回调,聊天/检索/飞轮完全照常。handler 只在
    # build_graph 的编译产物上挂一次(与 settings 的 with_config 链式叠加,spec D3)
    langfuse_client, langfuse_handler = build_langfuse(settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        # fail-fast:启动即探活,DB 连不上直接拒启;注入 store 的路径无引擎、自然不 ping
        if engine is not None:
            async with engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
        # ch09 T12 评估趋势定时器:仅生产形态且 eval_interval_hours > 0(默认 0 = 关)。
        # 作业注册表在本函数末尾已装配完(app.state.jobs),lifespan 启动时才取;
        # 循环体自吞单轮异常,忙时 JobBusyError 只 INFO——定时器永远不拦启动/关停
        timer = None
        if engine is not None and settings.eval_interval_hours > 0:
            timer = asyncio.create_task(
                run_eval_trend_timer(app.state.jobs, settings.eval_interval_hours))
            app.state.eval_timer = timer   # 强引用(app.state 持有),防被 GC 提前回收
        yield
        if timer is not None:              # 关停:取消 + 吞 CancelledError,不让定时器拦退出
            timer.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await timer
        # ch09 观测收尾:flush + shutdown(异常只 WARN,可观测是旁路,不拦关停)
        shutdown_langfuse(langfuse_client)

    # ch05 编排:LangGraph 整机图成为 /api/chat 唯一编排(旧 ChatService 手写编排退役)。
    # 图组装零外呼,InMemory 形态也 compile;checkpointer 缺省 InMemorySaver——同进程
    # 续聊以图内状态为事实源,进程重启后由服务层从 store 重灌历史
    # ch08 工具审计:生产形态模型发起的调用落 tool_audit_logs;InMemory 无 DB 通道 → None。
    # 单一实例:引擎以 self.audit(**kwargs) 调用,故传 repo 的绑定方法 log(Task 8 服务层
    # 直调同一 repo 的 log——不给 repo 加 __call__,只留一条路)
    audit_repo = ToolAuditRepo(session_factory) if engine is not None else None
    graph = build_graph(
        llm=llm,
        intent_llm=intent_model or chat_model or get_chat_model(settings, temperature=0),
        resolve_llm=resolve_llm,
        intent_small_llm=intent_small_llm,
        expand_llm=expand_llm,
        settings=settings,
        store=store,
        ctx_store=ctx_store,
        summarizer=summarizer,
        audit=audit_repo.log if audit_repo is not None else None,
        # ch09 观测:handler 编译时挂一次(逐轮复用);未配置时 None = 不挂
        callbacks=[langfuse_handler] if langfuse_handler is not None else None,
    )
    # ch08 Task 8:服务层放弃确认补「权限拒绝」审计——与图共用同一个 repo 实例
    chat_service = GraphChatService(graph, store, settings, toolkit_builder,
                                    audit_repo=audit_repo)

    # 提取链按 spec §5.3 用 temperature=0:生产路径单独建低温实例(与对话模型互不影响);
    # 注入 chat_model(测试)时直接复用注入对象;注入 extraction_runnable(路由测试)时无需模型
    extraction_service = ExtractionService(
        llm=(chat_model or get_chat_model(settings, temperature=0)) if extraction_runnable is None else None,
        settings=settings,
        override_runnable=extraction_runnable,
    )

    app = FastAPI(title="AI 客服", lifespan=lifespan)
    app.state.store = store
    # ch09 诊断:飞轮处理器(T7 生产形态唯一实例,落池触发与 flywheel-process 作业共用)
    app.state.flywheel = flywheel
    # ch09 T12:定时器未起时也显式置 None(lifespan 只在生产形态 + 间隔 > 0 时替换成任务,
    # 诊断读它不会被 AttributeError 挡住)
    app.state.eval_timer = None
    # ch08 诊断:只反映真正接进默认 builder 的实例;InMemory/注入 toolkit_builder 形态为 None
    app.state.plugin_runtime = plugin_runtime
    app.state.mcp_source = wired_mcp_source
    # ch07 探针/诊断:生产形态为实例,InMemory 单测形态 None(装配形态可观测)
    app.state.ctx_store = ctx_store
    app.state.summarizer = summarizer
    # ch07 D7/D17 启动自检(装配收尾,单点):预算报告 INFO 作口径校准(实测 vs 预留);
    # 不足时 ERROR——滑窗连一轮用户原话都装不下,「只压窗口不压旋钮」验收即看这行
    logger.info("[ctx:budget] %s", budget_report(settings))
    if is_insufficient(settings):
        logger.error("%s", insufficiency_message(settings))
    # ch07 D9 启动自检(终审 I4):三条人设 prompt 的实测 token vs system_reserve_tokens
    # 一行打齐作口径校准;任一路超预留 WARN——改 prompt 或改口径必须连预算一起复核,
    # 只改一边净效果反向。实测与预算同源(count_tokens 唯一口径)。
    prompt_tokens = {
        "business": count_tokens(AGENT_BUSINESS_SYSTEM_PROMPT),
        "knowledge": count_tokens(AGENT_KNOWLEDGE_SYSTEM_PROMPT),
        "after_sales": count_tokens(AGENT_AFTER_SALES_SYSTEM_PROMPT),
    }
    logger.info("[ctx:prompt_calib] business=%d knowledge=%d after_sales=%d reserve=%d",
                prompt_tokens["business"], prompt_tokens["knowledge"],
                prompt_tokens["after_sales"], settings.system_reserve_tokens)
    for route, n in prompt_tokens.items():
        if n > settings.system_reserve_tokens:
            logger.warning("[ctx:prompt_calib] %s 人设实测 %d token 超 system 预留 reserve=%d,"
                           "请调大 SYSTEM_RESERVE_TOKENS 或精简 prompt", route, n,
                           settings.system_reserve_tokens)
    app.include_router(create_chat_router(chat_service, settings))
    app.include_router(create_extract_router(extraction_service, settings))
    # 知识库录入页(/kb):DB 支撑的管理页,仅在自建引擎的生产形态挂载(InMemory 单测形态无 DB 依赖)
    if engine is not None:
        # 懒构造 embedder/store,装配期不依赖 SiliconFlow/Milvus 在线
        app.include_router(create_kb_router(session_factory, settings))
        # ch04 评估报告/编造台账(/api/rag-eval):同款条件;artifact_path 用默认
        # data/rag_eval.json 真文件(只读产物,指标不在 web 层重算)
        app.include_router(create_rag_eval_router(session_factory, settings))
        # ch05 工单端点(/api/tickets):前端「建工单」按钮的后端面,内部直调 ch02
        # make_create_ticket 工具本体(写 tickets 表 + 会话置「已转人工」),同款条件
        app.include_router(create_tickets_router(session_factory))
        # ch06 退款端点(/api/refunds):GET reasons 纯静态常量,POST 写 tickets 表
        # (不改会话状态);POST 需 DB 通道,挂载条件随 tickets
        app.include_router(create_refunds_router(session_factory))
        # ch07 D16 多会话只读接口(/api/conversations):侧栏列表 + 历史回载,同款条件
        app.include_router(create_conversations_router(session_factory, settings))
        # ch09 T8 审核后台(/api/review/queue):队列/详情/通过(写库+向量化)/驳回;
        # embedder/store 懒构造,装配期零外呼
        app.include_router(create_review_router(session_factory, settings))
        # ch09 T9 点踩接口(/api/feedback):生产形态挂载并把 on_new 绑到飞轮单例
        # (spec D12 落池即触发);graph 是服务层同一张编译图,回捞当轮 checkpoint
        app.include_router(create_feedback_router(session_factory, graph,
                                                  on_new=flywheel.on_new))
        # 分类器验收面板(/api/classifier):只读 data/classifier/reports 产物 + 试分类代理 :8110。
        # 分类器是旁路:这里不建模型、不 import torch/onnxruntime;服务离线只影响试分类。
        app.include_router(create_classifier_router(settings))
        #  主题分布只读接口(/api/topics/distribution):池归类结果按 17 类聚合,
        # /topics 页消费;无 DB 通道的 InMemory 形态不挂
        app.include_router(create_topics_router(session_factory))

    # ch04 作业运行器(白名单见 app/core/jobs.py):显式注入(测试 fake registry)→ 无论引擎
    # 形态都挂(设计决定:显式注入即强制挂载);缺省仅生产形态构造 build_default_registry
    # 七作业注册表(/kb 五 POST 直调端点已随之删除,spec §7「不留第二入口」);
    # InMemory 单测形态不挂(无作业可跑)
    if job_runner is None and engine is not None:
        # 飞轮注入同一份单例(spec D12):作业兜底与落池触发共用一把单飞锁
        job_runner = JobRunner(build_default_registry(session_factory, settings,
                                                      flywheel=flywheel))
    if job_runner is not None:
        app.state.jobs = job_runner  # 页面/诊断取用(T12 定名)
        app.include_router(create_jobs_router(job_runner))

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        """客服对话页(自包含单文件,同源无 CORS)。"""
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    @app.get("/kb", include_in_schema=False)
    async def kb() -> FileResponse:
        """知识库录入页(材料清单/切块预览/手工录入/向量化补 Pending/检索自测)。"""
        return FileResponse(Path(__file__).parent / "static" / "kb.html")

    @app.get("/review", include_in_schema=False)
    async def review() -> FileResponse:
        """审核后台(ch09:待审队列/通过驳回/评估趋势/意图成本,数据全走 /api/review/*)。"""
        return FileResponse(Path(__file__).parent / "static" / "review.html")

    # 页面只是静态文件,InMemory 形态也挂;数据接口未挂载时页面容错显示「去跑一次」
    @app.get("/rag-eval", include_in_schema=False)
    async def rag_eval() -> FileResponse:
        """RAG 评估报告页(只读产物渲染 + 编造台账处置 + 就地重跑)。"""
        return FileResponse(Path(__file__).parent / "static" / "rag_eval.html")

    @app.get("/topics", include_in_schema=False)
    async def topics() -> FileResponse:
        """主题分布页(17 类问题量,数据走 /api/topics/distribution)。"""
        return FileResponse(Path(__file__).parent / "static" / "topics.html")

    @app.get("/acceptance", include_in_schema=False)
    async def acceptance() -> FileResponse:
        """分类器验收页(训练曲线/阈值扫描/每类指标/混淆矩阵/错例/试分类,数据走 /api/classifier/*)。"""
        return FileResponse(Path(__file__).parent / "static" / "acceptance.html")

    @app.get("/admin", include_in_schema=False)
    async def admin() -> FileResponse:
        """后台总览:六个模块(知识库/评估/飞轮/主题/验收/观测)一屏看全,点卡片进对应页。"""
        return FileResponse(Path(__file__).parent / "static" / "admin.html")

    return app


def __getattr__(name: str):
    if name == "app":
        app = create_app()
        globals()["app"] = app  # 记忆化:后续访问复用同一实例(惰性与 fail-fast 不变)
        return app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
