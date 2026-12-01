"""日志（logging）最小示例 - 理解「加日志」是怎么回事。

对比 print 和 logging 的区别，并展示 logging 的四个核心能力：
1. 分级（INFO / WARNING / ERROR）
2. 自动带时间戳、模块名、行号
3. 写到文件
4. 一键调整日志详细程度

运行：python -m examples.test_logging_demo
"""
import logging
import time


def configure_logging():
    """配置日志：格式 + 级别 + 同时输出到屏幕和文件。"""
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    logging.basicConfig(
        level=logging.INFO,          # 只显示 INFO 及以上级别
        format=fmt,
        handlers=[
            logging.StreamHandler(),  # 输出到屏幕
            logging.FileHandler("demo.log", encoding="utf-8"),  # 同时写到文件
        ],
    )


def simulate_llm_call(model: str):
    """模拟一次大模型调用，用日志记录关键过程。"""
    logger = logging.getLogger("hello_agents.llm")  # 每个模块用模块名做 logger 名

    start = time.time()
    logger.info("开始调用大模型，模型=%s", model)  # 记录正常事件

    time.sleep(0.3)  # 假装模型在算

    elapsed = time.time() - start

    if elapsed > 1.0:
        logger.warning("模型调用偏慢，耗时=%.2f秒", elapsed)  # 记录警告
    else:
        logger.info("模型调用完成，耗时=%.2f秒", elapsed)

    return "你好，我是 AI"


def main():
    configure_logging()

    # 记录一次正常调用
    simulate_llm_call("deepseek-chat")

    # 模拟一次出错
    logger = logging.getLogger("hello_agents.llm")
    try:
        raise ValueError("余额不足")
    except ValueError:
        logger.error("模型调用失败", exc_info=True)  # exc_info=True 会带上完整堆栈

    # 演示 DEBUG 级别（默认不显示，因为级别设为 INFO）
    logger.debug("这条 DEBUG 日志默认不会显示")

    print("\n（日志已同时写入 demo.log 文件，可打开查看）")


if __name__ == "__main__":
    main()
