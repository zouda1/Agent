# 配置文件处理（config_handler.py）：load_config() 读 config/agent.yml -> dict（lru_cache 只读一次）
from functools import lru_cache

import yaml

from utils.path_tool import PROJECT_ROOT, resolve_path

# 配置文件的位置：智能体项目/config/agent.yml
CONFIG_FILE = PROJECT_ROOT / "config" / "agent.yml"


@lru_cache(maxsize=1)
def load_config() -> dict:
    """读取 agent.yml 并返回字典（整个程序只真正读一次文件）"""
    return yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8"))


def get_rag_config() -> dict:
    """取 RAG 那一块配置（配置里的 rag: 下面的内容）"""
    return load_config().get("rag", {})


if __name__ == "__main__":
    print("项目根目录：", PROJECT_ROOT)
    print("配置内容：", load_config())
    print("向量库目录：", resolve_path(get_rag_config()["chroma_dir"]))
