# =============================================================
# 路径工具（path_tool.py）
#
# 作用：统一算出"项目根目录"，并把配置里的相对路径变成绝对路径。
# 为什么要它：不同地方（rag / tools / utils）都要拼路径，
#            统一从这里取，改目录结构时只改这一个文件。
# =============================================================
from pathlib import Path

# 语法：Path(__file__) 把"当前这个 py 文件路径"包装成 Path 对象
#      .resolve() 转成绝对路径（把 .. 之类的相对符号算清楚）
#      .parent 取上一层文件夹 = utils/
#      .parent.parent = 再上一层 = 智能体项目/（项目根目录）
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def resolve_path(relative: str | Path) -> Path:
    """把配置里的相对路径（如 "../文件MD5网站/chroma_db"）拼接成绝对路径

    语法：Path 对象之间用 / 可以直接拼子路径（写法像除法但不是真除法）
    如果传入的本身就是绝对路径，Path 的 / 运算会原样返回它，不会重复拼接
    """
    return (PROJECT_ROOT / relative).resolve()
