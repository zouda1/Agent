# =============================================================
# 提示词加载工具（prompt_loader.py）
#
# 作用：把提示词从 prompts/*.txt 文件里读出来，变成字符串。
# 为什么单独放文件：提示词经常改，放 txt 里改完直接运行，
#                  不用碰 Python 代码，也不容易改坏格式。
# =============================================================
from utils.config_handler import load_config
from utils.path_tool import resolve_path


def load_prompt(name: str) -> str:
    """按名字加载提示词

    参数 name：config/agent.yml 里 prompts 段的键名
              "main" -> prompts/main_prompt.txt（智能体系统提示词）
              "rag"  -> prompts/rag_summarize.txt（RAG 总结提示词）
    返回：提示词全文（字符串）
    """
    # 语法：dict.get(键, 默认值) 取不到时不报错，而是返回默认值
    prompts = load_config().get("prompts", {})
    relative_path = prompts.get(name)
    if not relative_path:
        # 语法：raise 主动抛异常，让问题尽早暴露（比默默返回空字符串好排查）
        raise FileNotFoundError(f"配置里没有名为 {name} 的提示词，请检查 config/agent.yml 的 prompts 段")

    file_path = resolve_path(relative_path)
    if not file_path.exists():
        raise FileNotFoundError(f"提示词文件不存在：{file_path}")

    # 语法：.strip() 去掉首尾多余的空白/换行，避免提示词带奇怪空行
    return file_path.read_text(encoding="utf-8").strip()


if __name__ == "__main__":
    print("main 提示词预览：", load_prompt("main")[:60], "...")
