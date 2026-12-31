# =============================================================
# 向量库服务（rag/vector_store.py -> class VectorStoreService）
#
# 对应图里右上角那个方框，里面四个东西：
#   self.vector_store -> Chroma 持久化向量库对象
#   self.spliter       -> 文本切分器
#   load_document()    -> 读文件变成 Document
#   get_retriever()    -> 取"检索器"
#
# 和原来 文件MD5网站/vector_stores.py 的关系：
#   这里是同一套逻辑的"智能体版"，配置改成从 config/agent.yml 读。
#   最重要的一点：指向同一个 Chroma 目录 + 同一个集合名（knowledge_base），
#   所以智能体和原来的 RAG 网页查的是【同一份桶装水知识库】，
#   在原项目里新增/修改知识文档，智能体这边启动时自动增量同步，不用管两份。
# =============================================================
import hashlib
import json
import warnings

warnings.filterwarnings("ignore", message=".*langchain-community.*", category=DeprecationWarning)

from dashscope import TextReRank
# TextReRank：百炼重排模型客户端，给"问题 + 资料块"逐对打分
from langchain_chroma import Chroma
# Chroma：持久化向量库（存硬盘，程序重启后向量还在）
from langchain_community.document_loaders import TextLoader
# TextLoader：读单个 txt 文件 -> Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
# RecursiveCharacterTextSplitter：把长文档切成小块

from model.factory import get_api_key, get_embed_model
from utils.config_handler import get_rag_config, load_config
from utils.logger_handler import get_logger
from utils.path_tool import resolve_path

logger = get_logger("vector_store")


def md5_of_bytes(data: bytes) -> str:
    """字节内容 -> MD5 字符串（用来判断文件内容有没有变）"""
    # 语法：hashlib.md5(字节).hexdigest() 得到 32 位小写十六进制字符串
    return hashlib.md5(data).hexdigest()


class VectorStoreService:
    """向量库服务：负责 加载文档 -> 切分 -> 入库 -> 检索（带重排和阈值）"""

    def __init__(self, k: int | None = None):
        self.cfg = get_rag_config()
        self.k = k or self.cfg["search_k"]          # 最终返回几块资料

        # ① 向量模型：文字 -> 向量
        self.embed_model = get_embed_model()
        # 重排模型名配在 agent.yml 的顶层（模型配置区），不在 rag 段里，所以单独取
        self.rerank_model = load_config()["rerank_model"]

        # ② 文本切分器：把长文档切成小块（参数在 agent.yml 的 rag 段）
        self.spliter = RecursiveCharacterTextSplitter(
            chunk_size=self.cfg["chunk_size"],
            chunk_overlap=self.cfg["chunk_overlap"],
        )

        # ③ 连接（不存在就自动创建）Chroma 向量库
        #    注意 persist_directory 指向的是原项目的 chroma_db，两边共用一份数据
        self.vector_store = Chroma(
            collection_name=self.cfg["collection_name"],
            persist_directory=str(resolve_path(self.cfg["chroma_dir"])),
            embedding_function=self.embed_model,
            collection_metadata={"hnsw:space": self.cfg["collection_distance"]},
        )

        # ④ 读清单 + 增量同步（知识库目录里的文件变了才重新入库，没变就跳过）
        self.manifest = self._load_manifest()
        self._sync()

    # ---------- 清单（记录每个文件 md5 和入库后的块 id） ----------
    def _manifest_path(self):
        return resolve_path(self.cfg["manifest_file"])

    def _load_manifest(self) -> dict:
        """读 kb_manifest.json -> {文件名: {"md5": "...", "ids": [块id...]}}"""
        path = self._manifest_path()
        if path.exists():
            # 语法：json.loads(字符串) 把 JSON 文本变回 Python 字典
            return json.loads(path.read_text(encoding="utf-8"))
        return {}                     # 文件不存在 = 第一次运行

    def _save_manifest(self):
        """把清单写回文件（ensure_ascii=False 让中文原样保存不乱码）"""
        self._manifest_path().write_text(
            json.dumps(self.manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # ---------- 加载文档 ----------
    def load_document(self, file_path) -> list:
        """读一个 txt 文件 -> [Document, ...]，并给每个 Document 打上"来源文件名"标记"""
        docs = TextLoader(str(file_path), encoding="utf-8").load()
        for doc in docs:
            # 语法：doc.metadata 是个字典，用来存"这份资料的附加信息"
            doc.metadata["filename"] = file_path.name   # 回答时标注来源用
        return docs

    # ---------- 增量同步：文件没变不重复花钱算向量 ----------
    def _sync(self):
        uploads_dir = resolve_path(self.cfg["uploads_dir"])
        if not uploads_dir.exists():
            logger.warning("知识库目录不存在：%s", uploads_dir)
            return

        added = updated = removed = skipped = 0
        # 语法：字典推导式 {k: v for ...} 一行造出 {文件名: Path对象}
        current_files = {p.name: p for p in sorted(uploads_dir.glob("*.txt"))}

        # 1) 清单里有、目录里已经没有的文件 -> 删掉它在向量库里的块
        for name in list(self.manifest.keys()):
            if name not in current_files:
                old_ids = self.manifest[name]["ids"]
                if old_ids:
                    self.vector_store.delete(ids=old_ids)   # 语法：按 id 从向量库删除
                del self.manifest[name]
                removed += 1

        # 2) 逐个处理目录里的文件：新增 / 内容变了 / 没变
        for name, path in current_files.items():
            md5 = md5_of_bytes(path.read_bytes())      # 算文件内容 MD5
            old = self.manifest.get(name)              # 清单里的旧记录

            if old and old["md5"] == md5:
                skipped += 1                           # 内容没变 -> 跳过
                continue

            if old:
                if old["ids"]:
                    self.vector_store.delete(ids=old["ids"])   # 内容变了 -> 先删旧块
                updated += 1
            else:
                added += 1                             # 新文件

            # 加载 -> 切分 -> 入库
            docs = self.load_document(path)
            split_docs = self.spliter.split_documents(docs)
            # 每块一个固定 id：文件名-序号-md5前8位（内容一变 md5 跟着变，不会和旧块冲突）
            ids = [f"{name}-{i}-{md5[:8]}" for i in range(len(split_docs))]
            self.vector_store.add_documents(split_docs, ids=ids)   # 算向量 + 存原文
            self.manifest[name] = {"md5": md5, "ids": ids}

        self._save_manifest()
        if added or updated or removed:
            logger.info("向量库同步完成：新增 %s，更新 %s，删除 %s，未变 %s", added, updated, removed, skipped)

    # ---------- 检索（两阶段：向量粗排 -> 重排精排 -> 阈值过滤） ----------
    def _rerank(self, question: str, docs: list) -> list:
        """让重排模型给每个候选块打相关度分 -> [(Document, 分数), ...]（已按分数从高到低）"""
        resp = TextReRank.call(
            model=self.rerank_model,
            query=question,                                # 用户的问题
            documents=[d.page_content for d in docs],      # 候选块文本
            top_n=len(docs),                               # 全部返回，后面自己截取
            return_documents=False,                        # 不需要回传原文（省流量）
            api_key=get_api_key(),                         # 用同一个百炼密钥
        )
        # 语法：resp.output.results 每项有 index（对应原来第几个块）和 relevance_score（0~1）
        return [(docs[r.index], r.relevance_score) for r in resp.output.results]

    def search(self, question: str) -> list:
        """检索知识库 -> 相关度达标的前 k 块 Document 列表；一块都不达标就返回空列表"""
        # ① 向量粗排：多取一些候选（宁多勿漏，交给重排去筛）
        candidates = self.vector_store.similarity_search_with_relevance_scores(
            question, k=self.cfg["rerank_coarse_k"]
        )
        if not candidates:
            return []
        docs = [doc for doc, _ in candidates]

        # ② 重排精排；重排接口失败（欠费/网络/限流）就降级用向量分数，保证还能用
        try:
            ranked = self._rerank(question, docs)
        except Exception as e:
            logger.warning("重排调用失败，降级为向量分数排序：%s", e)
            return [doc for doc, score in candidates[: self.k] if score >= 0.5]

        # ③ 取重排后的前 k 块，并丢掉低于阈值的块（相关性太差宁可不答，防止瞎编）
        return [doc for doc, score in ranked[: self.k] if score >= self.cfg["min_rerank_score"]]

    def get_retriever(self):
        """返回标准检索器（给 LCEL 链用：输入问题 -> 输出 k 个 Document）
        注意：这条路不经过重排和阈值过滤，问答请优先用 search()"""
        return self.vector_store.as_retriever(search_kwargs={"k": self.k})


# ---------- 直接运行本文件 = 自测向量库和检索 ----------
if __name__ == "__main__":
    vs = VectorStoreService()
    found = vs.search("桶装水多少钱一桶？")
    print(f"检索到 {len(found)} 块相关资料：")
    for i, doc in enumerate(found, 1):
        source = doc.metadata.get("filename", "未知来源")
        print(f"[{i}]（来源：{source}）{doc.page_content[:50]}...")
