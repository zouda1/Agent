# 提示词加载工具（prompt_loader.py）：load_prompt(name) 按配置键读 prompts/*.txt
from utils.config_handler import load_config
from utils.path_tool import resolve_path


def load_prompt(name: str) -> str:
    """按名字加载提示词

    参数 name：config/agent.yml 里 prompts 段的键名
              "main" -> prompts/main_prompt.txt（智能体系统提示词）
              "rag"  -> prompts/rag_summarize.txt（RAG 总结提示词）
    返回：提示词全文（字符串）
    """
    prompts = load_config().get("prompts", {})
    relative_path = prompts.get(name)
    if not relative_path:
        raise FileNotFoundError(f"配置里没有名为 {name} 的提示词，请检查 config/agent.yml 的 prompts 段")

    file_path = resolve_path(relative_path)
    if not file_path.exists():
        raise FileNotFoundError(f"提示词文件不存在：{file_path}")

    return file_path.read_text(encoding="utf-8").strip()


if __name__ == "__main__":
    print("main 提示词预览：", load_prompt("main")[:60], "...")
