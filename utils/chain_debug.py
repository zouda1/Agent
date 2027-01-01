# 链调试工具（chain_debug.py）：extract_text() / preview() / show_messages()


def extract_text(content) -> str:
    """把消息的 content 转成纯文本

    为什么要转：模型返回的 content 可能是
      ① 普通字符串           "你好"
      ② 内容块列表           [{"type": "text", "text": "你好"}]
      ③ 空字符串/None        （比如只发起了工具调用、没有文字）
    统一处理后，上层代码只管拿字符串就行。
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = []
        for block in content:
            if isinstance(block, dict):
                texts.append(block.get("text", ""))
            elif isinstance(block, str):
                texts.append(block)
        return "".join(texts)
    return str(content)


def preview(text: str, max_len: int = 80) -> str:
    """截取前 max_len 个字符做预览，太长的地方用 ... 代替（日志里好看）"""
    text = (text or "").replace("\n", " ")
    return text if len(text) <= max_len else text[:max_len] + "..."


def show_messages(messages) -> None:
    """调试用：打印整段消息列表，能看到 用户 / 模型 / 工具 每一步的动作"""
    print("\n========== 会话消息列表 ==========")
    for msg in messages:
        msg_type = getattr(msg, "type", "?")
        text = extract_text(getattr(msg, "content", ""))
        tool_calls = getattr(msg, "tool_calls", None) or []
        if tool_calls:
            names = [tc.get("name", "?") for tc in tool_calls]
            print(f"[{msg_type}] 要调用工具：{names}")
        if text:
            print(f"[{msg_type}] {preview(text, 200)}")
    print("=================================\n")
