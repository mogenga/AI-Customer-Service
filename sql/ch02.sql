-- =============================================================
-- ch02 · Function Calling 工具链 · 建表 DDL
-- 本章新建:faq / conversations / messages / tickets 四张表
-- 商品、订单、物流走工具内 mock,不建表
-- 全库统一 ENGINE=InnoDB、CHARSET=utf8mb4
-- 建表顺序:先 conversations,再依赖它的 messages / tickets
-- =============================================================

-- 本文件是 UTF-8;docker-entrypoint 初始化时 mysql 客户端默认按 latin1 读,
-- 不显式声明会把 ENUM 标签/注释双重编码(进行中 → è¿›è¡Œä¸­),Python 侧写入即报 Data truncated
SET NAMES utf8mb4;

-- 会话壳:一通对话的统一身份,messages / tickets 都引用它
CREATE TABLE conversations (
  id          BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '会话主键',
  user_id     VARCHAR(64)     NOT NULL                COMMENT '用户标识',
  status      ENUM('进行中','已转人工','已结束') NOT NULL DEFAULT '进行中' COMMENT '处理状态',
  created_at  DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '开启时间',
  updated_at  DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',
  PRIMARY KEY (id),
  KEY idx_user_id (user_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='客服会话';

-- 消息流水:一通会话底下挂 N 条,role 对齐 Chat Completions 协议
CREATE TABLE messages (
  id              BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '消息主键',
  conversation_id BIGINT UNSIGNED NOT NULL                COMMENT '所属会话',
  role            ENUM('user','assistant','tool') NOT NULL COMMENT '角色:用户/助手/工具结果',
  content         TEXT            NULL                     COMMENT '消息正文,assistant 纯工具调用时可为空',
  tool_calls      JSON            NULL                     COMMENT 'assistant 消息带的工具调用申请单',
  tool_call_id    VARCHAR(64)     NULL                     COMMENT 'tool 消息对应的申请单 id,回灌时对号入座',
  created_at      DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '产生时间',
  PRIMARY KEY (id),
  KEY idx_conversation_id (conversation_id),
  CONSTRAINT fk_messages_conversation FOREIGN KEY (conversation_id) REFERENCES conversations (id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='会话消息流水';

-- FAQ 问答对:query_faq 的数据源;ch03 起检索改走向量库,这张表退居原始录入
CREATE TABLE faq (
  id          BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT 'FAQ 主键',
  question    VARCHAR(512)    NOT NULL                COMMENT '问题',
  answer      TEXT            NOT NULL                COMMENT '答案',
  category    VARCHAR(64)     NOT NULL                COMMENT '分类',
  created_at  DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
  updated_at  DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',
  PRIMARY KEY (id),
  KEY idx_category (category)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='常见问答';

-- 人工工单:create_ticket 落地,工单号当业务主键
CREATE TABLE tickets (
  ticket_no       VARCHAR(32)     NOT NULL                COMMENT '工单号,如 T20260701008',
  conversation_id BIGINT UNSIGNED NOT NULL                COMMENT '关联会话,可倒查当时聊了什么',
  description     TEXT            NOT NULL                COMMENT '问题描述',
  ticket_type     ENUM('售后','投诉','咨询') NOT NULL     COMMENT '工单类型',
  status          ENUM('待处理','已处理') NOT NULL DEFAULT '待处理' COMMENT '处理状态',
  created_at      DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
  PRIMARY KEY (ticket_no),
  KEY idx_conversation_id (conversation_id),
  CONSTRAINT fk_tickets_conversation FOREIGN KEY (conversation_id) REFERENCES conversations (id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='人工工单';

-- =============================================================
-- 测试数据(faq)
-- 刻意不含「邮费」「运费」相关条目 —— 验收 3 的漏召回是预期结果
-- 注意:/docker-entrypoint-initdb.d 只在数据卷首次初始化时执行;
--       改动本文件后需 docker compose down -v && docker compose up -d 重建
-- =============================================================
INSERT INTO faq (question, answer, category) VALUES
('退货政策是什么?签收后还能退吗?', '签收后 7 天内支持无理由退货(商品需保持完好,赠品一并退回);15 天内出现质量问题可退换。具体以商品详情页与平台规则为准。', '售后'),
('换货政策是什么?', '商品存在质量问题,签收后 15 天内可申请换货,换商品包邮;非质量问题暂不支持无理由换货。', '售后'),
('退款多久到账?', '退货商品验收通过后,退款原路返回,1-3 个工作日内到账;大促期间可能顺延 1-2 天。', '售后'),
('什么时候发货?', '现货商品 24 小时内发货;预售商品以详情页标注的发货时间为准;法定节假日顺延。', '物流'),
('发票怎么开?', '下单时可在结算页选择电子普通发票或增值税专用发票;电子发票在确认收货后 24 小时内发送至您的邮箱。', '支付'),
('发票抬头开错了怎么改?', '未开票订单可在「我的订单-发票」中修改抬头后重新申请;已开票订单需申请红冲后重开,1 个工作日内完成。', '支付'),
('可以修改收货地址吗?', '订单未发货时可在「我的订单」中自助修改地址;已发货订单无法修改,可联系承运商改派。', '物流'),
('账号怎么注销?', '「我的-设置-账号与安全-注销账号」,注销前需结清款项并处理完进行中的订单,注销后数据不可恢复。', '账号');
