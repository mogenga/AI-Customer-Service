# app/api/routes_topics.py
"""主题分布只读接口(ch10 T15):17 类问题量 + 每类样例,供 /topics 页渲染。

一次 `list_all_with_text()` 全捞(数据量小),Python 侧按 `TOPIC_NAMES` 聚合,不写
MySQL JSON 函数:多标签行每个命中类各计一次;同文本在同类的多条只计一次样例
(计数仍逐行);samples 按文本去重取前 3。类目名与顺序全取自 taxonomy.py,不手抄。
空表返回 17 个零项、latest_classified_at=None(页面据此显示空态)。
装配:仅生产形态(自建引擎)挂载,条件同其它数据接口(见 app/main.py)。
"""
from collections import Counter

from fastapi import APIRouter

from app.core.taxonomy import TOPIC_NAMES
from app.repositories.topic_classifications import TopicClassificationsRepo

SAMPLES_PER_CLASS = 3


def create_topics_router(session_factory) -> APIRouter:
    router = APIRouter(prefix="/api/topics")

    @router.get("/distribution")
    async def distribution() -> dict:
        """17 类问题量 + 样例行;顺序即 taxonomy 的 TOPIC_CLASSES 顺序。"""
        async with session_factory() as s:
            rows = await TopicClassificationsRepo(s).list_all_with_text()
        counts: Counter[str] = Counter()
        samples: dict[str, list[str]] = {}
        for row in rows:
            text = row["text"] or ""
            for name in row["labels"]:
                counts[name] += 1
                bucket = samples.setdefault(name, [])
                # 空文本不进样例(与 list_unclassified 同口径);同文本只列一次
                if text and text not in bucket and len(bucket) < SAMPLES_PER_CLASS:
                    bucket.append(text)
        latest = max((r["classified_at"] for r in rows if r["classified_at"] is not None),
                     default=None)
        return {
            "total": len(rows),
            "latest_classified_at": (latest.isoformat(timespec="seconds")
                                     if latest is not None else None),
            "classes": [{"name": name, "count": counts[name],
                         "samples": samples.get(name, [])} for name in TOPIC_NAMES],
        }

    return router
