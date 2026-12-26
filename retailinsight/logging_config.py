"""统一日志配置（对齐计划 P0-1）。

替代散落各模块的 ``print`` 直出：分级（INFO/DEBUG/WARNING）、可落盘、可静默。
刻意保持最小实现（30 行内），不上 ELK/structlog —— 单机流水线的
排障需求是「stage 边界可追溯」，不是日志平台。

用法
----
    from retailinsight.logging_config import get_logger, setup_logging

    setup_logging()            # CLI 入口调用一次（main 里已接）
    log = get_logger(__name__)
    log.warning("降级路径留痕")   # 计划要求：所有降级/告警走 WARNING

级别
----
默认 INFO；``RETAILINSIGHT_LOG_LEVEL=DEBUG`` 可切 DEBUG（env 覆盖，同 P0-2 约定）。
"""
import logging
import os

_FMT = "%(asctime)s %(levelname)-7s %(name)s %(message)s"


def setup_logging(level: str | None = None) -> None:
    """初始化根日志配置。``level`` 缺省时读 env ``RETAILINSIGHT_LOG_LEVEL``。"""
    name = (level or os.environ.get("RETAILINSIGHT_LOG_LEVEL") or "INFO").upper()
    logging.basicConfig(level=getattr(logging, name, logging.INFO),
                        format=_FMT, force=True)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
