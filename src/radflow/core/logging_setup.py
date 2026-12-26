# -*- coding: utf-8 -*-
# Copyright (C) 2026 YoluDeer contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""控制台日志配置（spec 第 20、23 条，宪法 7.7）。

终端只显示 INFO 及以上级别的进度、警告与失败摘要，不打印完整异常堆栈；
不创建 logs/ 目录，也不向磁盘写入运行日志。
"""
from __future__ import annotations

import logging


class _NoTracebackFilter(logging.Filter):
    """剥离异常堆栈，只保留日志消息文本。"""

    def filter(self, record: logging.LogRecord) -> bool:
        record.exc_info = None
        record.exc_text = None
        return True


def configure_logging() -> None:
    """配置根 logger 的唯一控制台 handler；重复调用不会重复输出。"""
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
    root.setLevel(logging.INFO)

    # 外部模块或测试可能把命名 logger 钉在更高级别，统一放回 NOTSET，
    # 使其继承根 logger 的 INFO 级别。
    for name in ("radflow", "radiomics"):
        named = logging.getLogger(name)
        named.setLevel(logging.NOTSET)
        named.propagate = True

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter("%(message)s"))
    console_handler.addFilter(_NoTracebackFilter())
    root.addHandler(console_handler)
