
# =============================================================
# RAG 总结服务（rag/rag_service.py -> class RagSummarizeService）
#
# 对应图里中间那个方框，里面这些东西：
#   self.vector_store    -> 向量库服务（负责检索）
#   self.prompt_template -> 提示词模板（带 {context} {question} 占位符）
#   self.prompt_text     -> 提示词原文（从 prompts/rag_summarize.txt 读来）
#   self.retriever       -> 检索器（兼容备用）
#   self.model           -> 聊天模型
#   self.chain           -> 执行链：提示词模板 | 模型 | 取纯文本
#   _load_prompt_text()  -> 读提示词文件
#   _init_chain()        -> 组装执行链
#   _retrieve_docs()     -> 检索资料
#   rag_summarize()      -> 对外唯一入口：问题进 -> 回答出
#
# 它在整个智能体里的角色：
#   智能体自己不会背资料，它把这个类当成一个"工具"来调，
#   所以这里是"RAG 能力"和"Agent 大脑"的连接点。
# =============================================================
import warnings

warnings.filterwarnings("ignore", message=".*langchain-community.*", category=DeprecationWarning)

from langchain_core.output_parsers import StrOutputParser
# StrOutputParser：把模型返回的 AIMessage 转成纯字符串
from langchain_core.prompts import ChatPromptTemplate
# ChatPromptTemplate：聊天提示词模板

from model.factory import get_chat_model
from rag.vector_store import VectorStoreService
from utils.config_handler import get_rag_config
from utils.logger_handler import get_logger
from utils.prompt_loader import load_prompt

logger = get_logger("rag_service")


def format_docs(found_docs) -> str:
    """把检索到的 Document 列表拼成"带编号 + 来源"的参考资料文本
    语法：enumerate(列表, 1) 同时拿到 (序号从1开始, 元素)
    """
    parts = []
    for i, doc in enumerate(found_docs, 1):
        source = doc.metadata.get("filename", "未知来源")   # 取不到来源时给默认值
        parts.append(f"[{i}]（来源：{source}）\n{doc.page_content}")
    # 语法："\n\n".join(列表) 用空行把各段资料拼成一大段
    return "\n\n".join(parts)


class RagSummarizeService:
    """RAG 总结服务：对外只需要 rag_summarize(问题) -> 回答"""

    def __init__(self, vector_store: VectorStoreService | None = None):
        # 语法：A or B 短路运算：A 为 None 时才去创建新的向量库服务
        self.vector_store = vector_store or VectorStoreService()

        # ① 读提示词原文，并包成提示词模板
        self.prompt_text = self._load_prompt_text()
        # 语法：from_template(文本) 会把文本里的 {context}、{question} 当成占位符
        self.prompt_template = ChatPromptTemplate.from_template(self.prompt_text)

        # ② 检索器（备用：走标准 LCEL 管道时用；默认走 vector_store.search 两阶段检索）
        self.retriever = self.vector_store.get_retriever()

        # ③ 聊天模型
        self.model = get_chat_model()

        # ④ 组装执行链
        self.chain = self._init_chain()

    def _load_prompt_text(self) -> str:
        """从 prompts/rag_summarize.txt 读提示词（规则：只根据资料回答 + 防编造）"""
        return load_prompt("rag")

    def _init_chain(self):
        """组装执行链：提示词模板 -> 模型 -> 取纯文本
        语法：| 管道运算符把三个组件串成一条链，invoke 时数据从左往右流
        """
        return self.prompt_template | self.model | StrOutputParser()

    def _retrieve_docs(self, query: str) -> list:
        """检索资料：走 vector_store.search（向量粗排 + 重排 + 阈值过滤）"""
        return self.vector_store.search(query)

    def rag_summarize(self, query: str) -> str:
        """核心入口：问题 -> 检索 -> 没资料就拒答 -> 有资料就交给模型总结 -> 返回回答"""
        no_answer = get_rag_config()["no_answer_text"]

        # ① 检索资料；出错也不让智能体崩，返回一句提示文本
        try:
            found_docs = self._retrieve_docs(query)
        except Exception as e:
            logger.error("检索知识库出错：%s", e)
            return f"检索知识库时出错，请稍后重试（{e}）"

        # ② 一块达标的资料都没有 -> 直接拒答，不调用大模型（省钱 + 防幻觉）
        if not found_docs:
            logger.info("检索无结果，直接拒答。问题：%s", query)
            return no_answer

        # ③ 把资料拼成参考资料文本，塞进链里生成回答
        inputs = {
            "context": format_docs(found_docs),
            "question": query,
        }
        try:
            answer = self.chain.invoke(inputs)
        except Exception as e:
            logger.error("调用大模型失败：%s", e)
            return f"调用大模型失败，请稍后重试（{e}）"

        logger.info("RAG 回答完成，命中 %s 块资料", len(found_docs))
        return answer


# ---------- 直接运行本文件 = 命令行自测 RAG 工具 ----------
if __name__ == "__main__":
    service = RagSummarizeService()
    print("问：桶装水多少钱一桶？")
    print("答：", service.rag_summarize("桶装水多少钱一桶？"))
    print()
    print("问：今天天气怎么样？")          # 知识库里没有 -> 演示拒答
    print("答：", service.rag_summarize("今天天气怎么样？"))
