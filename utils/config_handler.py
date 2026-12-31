# =============================================================
# 配置文件处理（config_handler.py）
#
# 作用：读取 config/agent.yml，把配置变成一个 Python 字典。
# 好处：换模型 / 改阈值 / 换知识库目录 都只改 yml，不用动代码。
#
# 用法：from utils.config_handler import load_config
#       cfg = load_config()
#       cfg["rag"]["search_k"]   # 取 RAG 的检索块数
# =============================================================
from functools import lru_cache

import yaml

from utils.path_tool import PROJECT_ROOT, resolve_path

# 配置文件的位置：智能体项目/config/agent.yml
CONFIG_FILE = PROJECT_ROOT / "config" / "agent.yml"


# 语法：@lru_cache 装饰器 = "缓存结果"：函数第一次调用真正读文件，
#      之后同样的参数（这里没有参数）直接返回上次的结果，不用重复读磁盘
@lru_cache(maxsize=1)
def load_config() -> dict:
    """读取 agent.yml 并返回字典（整个程序只真正读一次文件）"""
    # 语法：read_text(encoding="utf-8") 按 UTF-8 读出整个文件文本，防中文乱码
    # 语法：yaml.safe_load(文本) 把 YAML 文本转成 Python 字典（比 eval 安全）
    return yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8"))


def get_rag_config() -> dict:
    """取 RAG 那一块配置（配置里的 rag: 下面的内容）"""
    return load_config().get("rag", {})


# 语法：if __name__ == "__main__": 直接运行本文件时才执行，被 import 时不执行
if __name__ == "__main__":
    print("项目根目录：", PROJECT_ROOT)
    print("配置内容：", load_config())
    print("向量库目录：", resolve_path(get_rag_config()["chroma_dir"]))
