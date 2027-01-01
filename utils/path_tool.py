# 路径工具（path_tool.py）：PROJECT_ROOT + resolve_path(相对路径 -> 绝对路径)
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def resolve_path(relative: str | Path) -> Path:
    """把配置里的相对路径（如 "../文件MD5网站/chroma_db"）拼接成绝对路径

    如果传入的本身就是绝对路径，Path 的 / 运算会原样返回它，不会重复拼接
    """
    return (PROJECT_ROOT / relative).resolve()
