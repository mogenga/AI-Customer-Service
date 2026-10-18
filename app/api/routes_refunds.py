# app/api/routes_refunds.py
"""退款端点(ch06):GET reasons 静态类目 + POST 退款申请落工单。

POST 只写 tickets 表、**不改 conversations.status**(spec §6.3:退款申请与 ch05
「建工单即转人工」分轨——退款走自助表单,会话保持「进行中」);description 形如
「退款申请|订单:1001|原因:质量问题」(_refund_description 导出供测试钉格式)。
校验口径同 tickets:conversation_id 以字符串进出、isdecimal 校验后转 int(isdigit
会放过上标数字「²」,int() 再炸);order_id 同理校验为非空纯数字串(空单号/
非数字 → 400,退款工单必须能定位订单);reason 必须在 REFUND_REASONS 固定类目内(400,
detail 回显全部类目帮前端对齐下拉)。两类失败都 503:装配形态没挂 DB 通道
(session_factory=None,reasons 仍可用)与库操作抛错,detail「稍后重试」由前端直接
展示。装配:仅生产形态挂载,条件同 tickets router(见 app/main.py)。
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.repositories.tickets import TicketRepo

# 退款原因固定类目(spec §6.3,前后端同源;GET /api/refunds/reasons 原样回传)
REFUND_REASONS = ["质量问题", "商品破损", "发错货", "少发漏发",
                  "七天无理由", "不想要了", "其他"]


def _refund_description(order_id: str, reason: str) -> str:
    """tickets.description 拼装(spec §6.3 钉格式,导出供测试逐字断言)。"""
    return f"退款申请|订单:{order_id}|原因:{reason}"


def create_refunds_router(session_factory) -> APIRouter:
    router = APIRouter(prefix="/api/refunds")

    class RefundRequest(BaseModel):
        conversation_id: str
        order_id: str
        reason: str

    @router.get("/reasons")
    async def refund_reasons() -> dict:
        # 防御性拷贝:调用方(或测试)改动返回列表不污柒模块常量
        return {"reasons": list(REFUND_REASONS)}

    @router.post("")
    async def create_refund(body: RefundRequest) -> dict:
        if not body.conversation_id.isdecimal():
            raise HTTPException(400, "conversation_id 必须是数字串")
        # 非空纯数字串(同 conversation_id 的 isdecimal 口径):退款工单必须始终带真实
        # 单号,空单号/非数字落库后无法定位订单
        if not body.order_id.isdecimal():
            raise HTTPException(400, "order_id 必须是非空数字串")
        if body.reason not in REFUND_REASONS:
            raise HTTPException(400, f"退款原因必须是:{'、'.join(REFUND_REASONS)}")
        if session_factory is None:
            raise HTTPException(503, "退款服务暂不可用,请稍后重试")
        try:
            async with session_factory() as s:
                ticket_no = await TicketRepo(s).create(
                    int(body.conversation_id), _refund_description(body.order_id, body.reason),
                    "售后")
        except Exception as exc:
            raise HTTPException(503, "退款申请提交失败,请稍后重试") from exc
        return {"ticket_no": ticket_no, "message": f"退款申请已提交,工单号 {ticket_no}"}

    return router
