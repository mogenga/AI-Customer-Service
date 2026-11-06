# app/api/routes_conversations.py
"""多会话只读接口(spec D16):前端侧栏的会话列表 + 历史回载,GET 只读、无鉴权(课程形态)。

- `GET /api/conversations?user_id=<str,缺省 guest>` → `{"items": [...]}`,updated_at 倒序;
  每项 {id, preview, summarized, created_at, updated_at}:
  preview = 该会话最早一条 user 消息 content 前 50 字(无消息 → "",不加省略号),
  summarized = summary 非空(IS NOT NULL AND <> '',有梗概 = 已进过摘要)。
- `GET /api/conversations/{cid}/messages` → 会话不存在(含 cid 非十进制数字串、
  或长度超出 BIGINT unsigned 20 位)→ 404,三种情形同一条文案;
  否则 {items: [{role, content, created_at}]} 按 id 升序,**只含 user 与正文非空 assistant**
  ——与上下文仓储读取侧同一条规则(spec D2 的 legacy 条款):老数据 tool 行与空正文行
  天然排除,前端不会看到工具帧。

防 N+1(裁定):会话列表一次查询;预览再一条——按会话取 MIN(user 消息 id) 后回连,
每个会话只回一行,不逐会话查库。装配:仅生产形态(自建引擎)挂载,条件同
tickets/refunds(见 app/main.py)。settings 参数与 create_kb_router 同形(装配对称),
本路由不取用。
"""
from fastapi import APIRouter, HTTPException
from sqlalchemy import and_, func, or_, select

from app.db.models import ConversationORM, MessageORM

PREVIEW_CHARS = 50
# 全部 404(非数字串 / 超长数字串 / 行不存在)共用同一条文案,前端据此统一按「查无此会话」处理
_NOT_FOUND = "会话不存在"


def _iso(dt) -> str:
    """DATETIME 秒级精度,isoformat 不带微秒尾巴(同 routes_rag_eval 口径)。"""
    return dt.isoformat(timespec="seconds")


def create_conversations_router(session_factory, settings) -> APIRouter:
    router = APIRouter(prefix="/api/conversations")

    @router.get("")
    async def list_conversations(user_id: str = "guest") -> dict:
        """该用户的会话列表(updated_at 倒序);两查询:N 个会话 + 一次批量取首问预览。"""
        async with session_factory() as s:
            convs = (await s.execute(
                select(ConversationORM)
                .where(ConversationORM.user_id == user_id)
                # id 作同秒次级键:DATETIME 秒级精度,同一秒建的会话否则序不定
                .order_by(ConversationORM.updated_at.desc(), ConversationORM.id.desc())
            )).scalars().all()
            previews: dict[int, str] = {}
            if convs:
                # 每个会话最早一条 user 消息:MIN(id) 分组后回连,单查询、每会话只回一行
                first_ids = (
                    select(MessageORM.conversation_id,
                           func.min(MessageORM.id).label("first_id"))
                    .where(MessageORM.conversation_id.in_([c.id for c in convs]),
                           MessageORM.role == "user")
                    .group_by(MessageORM.conversation_id)
                    .subquery()
                )
                rows = (await s.execute(
                    select(MessageORM.conversation_id, MessageORM.content)
                    .join(first_ids, MessageORM.id == first_ids.c.first_id)
                )).all()
                previews = {r.conversation_id: (r.content or "")[:PREVIEW_CHARS] for r in rows}
        return {"items": [{
            "id": c.id,
            "preview": previews.get(c.id, ""),
            # D16「summary 非空」:有梗概才亮「摘」徽标
            "summarized": c.summary is not None and c.summary != "",
            "created_at": _iso(c.created_at),
            "updated_at": _iso(c.updated_at),
        } for c in convs]}

    @router.get("/{cid}/messages")
    async def conversation_messages(cid: str) -> dict:
        """历史回载:只留 user 与正文非空 assistant(读取侧同 spec D2 规则),id 升序。"""
        # isdecimal 而非 isdigit:上标数字("²")过 isdigit 却过不了 int();非数字按不存在。
        # 长度上限同列宽 BIGINT unsigned(20 位):再长的纯数字串会撞 CPython 3.11+ 的
        # int() 4300 位限制炸成 500,而不鉴权 GET 上任何人都能打(评审 Important)。
        if not cid.isdecimal() or len(cid) > 20:
            raise HTTPException(404, _NOT_FOUND)
        async with session_factory() as s:
            conv = await s.get(ConversationORM, int(cid))
            if conv is None:
                raise HTTPException(404, _NOT_FOUND)
            rows = (await s.execute(
                select(MessageORM.role, MessageORM.content, MessageORM.created_at)
                .where(
                    MessageORM.conversation_id == conv.id,
                    # spec D2:老数据的 tool 行与空正文 assistant 行不进历史回载
                    or_(
                        MessageORM.role == "user",
                        and_(
                            MessageORM.role == "assistant",
                            MessageORM.content.is_not(None),
                            MessageORM.content != "",
                        ),
                    ),
                )
                .order_by(MessageORM.id.asc())
            )).all()
        return {"items": [{
            # content 契约是 str;user 行理论上总有正文,老数据若为 NULL 按空串出
            "role": r.role, "content": r.content or "", "created_at": _iso(r.created_at),
        } for r in rows]}

    return router
