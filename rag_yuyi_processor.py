#!/usr/bin/env python3
"""
RAG 语义切分处理器 — 基于语义相似度而非固定大小

编程 API（推荐）:
    from rag_processor import RAGPipeline

    rag = RAGPipeline(persist_dir="./my_index")
    rag.ingest("./docs", buffer_size=1, semantic_threshold=95)
    answer, sources = rag.query("什么是 RAG 技术？")

命令行:
    python rag_processor.py ingest ./docs
    python rag_processor.py query "问题"
    python rag_processor.py interactive
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from typing import Any, List, Optional, Tuple

from llama_index.core import (
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
)
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.node_parser import SentenceSplitter, SemanticSplitterNodeParser
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

import chromadb

# ── 纯本地 TF-IDF 嵌入（离线可用，无需下载模型） ──────────────────

# ── 嵌入模型工厂 ──────────────────────────────────────────────────────

class LocalHFEmbedding(BaseEmbedding):
    """本地加载的 HuggingFace 嵌入模型，绕过 llama-index 的兼容性检查。"""

    def __init__(self, model_name: str, **kwargs):
        super().__init__(**kwargs)
        from sentence_transformers import SentenceTransformer
        self._model = SentenceTransformer(model_name)

    def _get_text_embedding(self, text: str) -> List[float]:
        return self._model.encode(text).tolist()

    def _get_query_embedding(self, query: str) -> List[float]:
        return self._model.encode(query).tolist()

    async def _aget_text_embedding(self, text: str) -> List[float]:
        return self._get_text_embedding(text)

    async def _aget_query_embedding(self, query: str) -> List[float]:
        return self._get_query_embedding(query)

_EMBED_PROVIDERS: dict[str, tuple[type, dict]] = {
    "local": (
        LocalHFEmbedding,
        {"model_name": "/Users/wangshunmin/Desktop/wsm/ai/jukeai/第四期/trsanformers_test/BAAI/bge-large-zh-v1.5"},
    ),
    "openai": (OpenAIEmbedding, {"model": "text-embedding-ada-002"}),
    "huggingface": (
        HuggingFaceEmbedding,
        {"model_name": "BAAI/bge-small-zh-v1.5"},
    ),
}

def _build_embedding(provider: str, model_name: Optional[str] = None):
    if provider not in _EMBED_PROVIDERS:
        raise ValueError("不支持的嵌入 provider: %s" % provider)
    cls, kwargs = _EMBED_PROVIDERS[provider]
    if model_name:
        key = "model" if provider == "openai" else "model_name"
        kwargs = dict(kwargs, **{key: model_name})
    print("[rag] 嵌入模型: %s(%s)" % (cls.__name__, kwargs))
    return cls(**kwargs)

# ── LLM 工厂 ──────────────────────────────────────────────────────────

def _build_llm(provider: str, model_name: Optional[str] = None):
    providers = {
        "dashscope": ("llama_index.llms.dashscope", "DashScope", {"model": model_name or "qwen-turbo", "api_key": os.environ.get("DASHSCOPE_API_KEY", "")}),
        "openai": ("llama_index.llms.openai", "OpenAI", {"model": model_name or "gpt-3.5-turbo"}),
        "deepseek": ("llama_index.llms.deepseek", "DeepSeek", {"model": model_name or "deepseek-chat", "api_key": os.environ.get("DEEPSEEK_API_KEY", "")}),
        "ollama": ("llama_index.llms.ollama", "Ollama", {"model": model_name or "qwen2.5:7b", "request_timeout": 120.0}),
    }
    if provider not in providers:
        raise ValueError("不支持的 LLM provider: %s" % provider)
    mod_path, cls_name, kwargs = providers[provider]
    try:
        import importlib
        mod = importlib.import_module(mod_path)
        cls = getattr(mod, cls_name)
        llm = cls(**kwargs)
        print("[rag] LLM: %s(%s)" % (cls_name, kwargs))
        return llm
    except Exception:
        print("[rag] LLM provider '%s' 不可用，回退到纯检索模式" % provider)
        return None

# ── 向量存储工厂 ──────────────────────────────────────────────────────

def _build_vector_store(persist_dir: Optional[str]):
    if persist_dir is None:
        print("[rag] 向量存储: 内存模式（不持久化）")
        return None
    os.makedirs(persist_dir, exist_ok=True)
    chroma_path = os.path.join(persist_dir, "chroma_db")
    print("[rag] 向量存储: ChromaDB（持久化 → %s）" % chroma_path)
    db = chromadb.PersistentClient(path=chroma_path)
    collection = db.get_or_create_collection("rag_docs")
    return ChromaVectorStore(chroma_collection=collection)

# ── 文件加载（支持 .docx 用 python-docx） ─────────────────────────

def _load_files(file_paths):
    """加载文件列表，对 .docx 使用 python-docx，其他用 SimpleDirectoryReader。"""
    from llama_index.core import Document as LIDocument
    documents = []
    docx_files = []
    other_files = []

    for fp in file_paths:
        if fp.lower().endswith(".docx"):
            docx_files.append(fp)
        else:
            other_files.append(fp)

    # 用 python-docx 处理 .docx
    if docx_files:
        from docx import Document as DocxDoc
        for fp in docx_files:
            try:
                docx = DocxDoc(fp)
                text_parts = []
                for para in docx.paragraphs:
                    t = para.text.strip()
                    if t:
                        text_parts.append(t)
                for table in docx.tables:
                    for row in table.rows:
                        cells = [c.text.strip() for c in row.cells if c.text.strip()]
                        if cells:
                            text_parts.append(" | ".join(cells))
                full_text = "\n".join(text_parts)
                doc = LIDocument(text=full_text)
                doc.metadata["source"] = os.path.basename(fp)
                documents.append(doc)
            except Exception as e:
                print("[rag] 读取 %s 失败: %s" % (fp, e))

    # 其他文件用 SimpleDirectoryReader
    if other_files:
        import tempfile, shutil
        with tempfile.TemporaryDirectory() as tmpdir:
            for fp in other_files:
                shutil.copy2(fp, os.path.join(tmpdir, os.path.basename(fp)))
            reader = SimpleDirectoryReader(tmpdir, recursive=False)
            documents.extend(reader.load_data())

    return documents

# ── 中文句子切分器 ───────────────────────────────────────────────

def _chinese_sent_split(text: str) -> list:
    """Split Chinese text on sentence boundaries."""
    import re
    punct = "\u3002\uff1f\uff01" + chr(10)  # 。？！
    parts = re.split("(?<=[" + punct + "])", text)
    return [s.strip() for s in parts if len(s.strip()) > 2]



# ═══════════════════════════════════════════════════════════════════
# 编程 API — 直接 import 使用
# ═══════════════════════════════════════════════════════════════════

class RAGPipeline:
    """RAG 工作流封装，提供 ingest / query 编程接口。"""

    def __init__(
        self,
        persist_dir: str = "./rag_index",
        embed_provider: str = "local",
        embed_model: Optional[str] = None,
    ):
        self.persist_dir = persist_dir
        self.embed_provider = embed_provider
        self.embed_model = embed_model
        self._index: Optional[VectorStoreIndex] = None

    # ── 构建索引 ──

    def ingest(self, docs_dir: str, buffer_size: int = 1, semantic_threshold: int = 95, recursive: bool = True) -> VectorStoreIndex:
        """加载文档目录 → 语义切片 → 嵌入 → 构建索引。"""
        if not os.path.isdir(docs_dir):
            raise FileNotFoundError("文档目录不存在: %s" % docs_dir)
        print("[rag] 加载文档: %s" % docs_dir)

        # 收集所有文件
        import fnmatch
        all_files = []
        for root, dirs, files in os.walk(docs_dir):
            if not recursive and root != docs_dir:
                break
            for f in files:
                all_files.append(os.path.join(root, f))

        documents = _load_files(all_files)
        print("[rag] 共加载 %d 个文档" % len(documents))
        if not documents:
            raise ValueError("没有找到可处理的文档")
        return self._build_index(documents, buffer_size, semantic_threshold)

    def ingest_file(self, file_path: str, buffer_size: int = 1, semantic_threshold: int = 95) -> VectorStoreIndex:
        """加载单个文件 → 切片 → 嵌入 → 构建索引。"""
        if not os.path.isfile(file_path):
            raise FileNotFoundError("文件不存在: %s" % file_path)
        from llama_index.core import Document as LIDocument
        doc = LIDocument.from_file(file_path)
        print("[rag] 加载文件: %s" % file_path)
        return self._build_index([doc], buffer_size, semantic_threshold)

    def _build_index(self, documents: List, buffer_size: int, semantic_threshold: int) -> VectorStoreIndex:
        print("[rag] ===== documents (%d 个) =====" % len(documents))
        for i, doc in enumerate(documents):
            txt = doc.text if hasattr(doc, 'text') else str(doc)
            meta = doc.metadata if hasattr(doc, 'metadata') else {}
            print("[rag] doc[%d] source=%s 字符数=%d 前100字: %s" % (i, meta.get('source', '?'), len(txt), txt[:100]))

        Settings.embed_model = _build_embedding(self.embed_provider, self.embed_model)

        # ── 1. 创建语义切片器 ──
        # SemanticSplitterNodeParser 先用 SentenceSplitter 切成句子，
        # 再用 embed_model 计算相邻句子的语义相似度，
        # 在语义跳跃大的位置（低于 threshold 百分位）切开。
        # 这样每个 chunk 内语义连贯，比固定 token 数切片更自然。
        node_parser = SemanticSplitterNodeParser(
            embed_model=Settings.embed_model,
            buffer_size=buffer_size,
            breakpoint_percentile_threshold=semantic_threshold,
            sentence_splitter=_chinese_sent_split,
        )
        print("[rag] 语义切片: buffer_size=%d, threshold=%d%%" % (buffer_size, semantic_threshold))

        # ── 2. 创建向量存储 ──
        # ChromaDB 持久化到磁盘，存的是每个 chunk 的向量 + 原文
        # persist_dir=None 时用内存模式，不持久化
        vector_store = _build_vector_store(self.persist_dir)
        storage_context = StorageContext.from_defaults(vector_store=vector_store) if vector_store else None

        # ── 3. 执行切片 ──
        # node_parser(documents) 把原始 Document 按 chunk_size/chunk_overlap 切成多个 Node
        # 每个 Node 就是一个独立的文本片段，后续会分别生成向量
        chunks = node_parser(documents)
        print("[rag] ===== 切分后 chunks (%d 个) =====" % len(chunks))
        for i, node in enumerate(chunks):
            txt = node.get_content()
            print("[rag] chunk[%d] 字符数=%d 前80字: %s" % (i, len(txt), txt[:80]))
        print("[rag] ===== chunks 打印完毕 =====")

        # ── 4. 构建向量索引 ──
        # VectorStoreIndex.from_documents():
        #   ① transformations=[node_parser]   → 对 documents 再次执行切片（切出 Node）
        #   ② 对每个 Node 调用 embed_model     → 生成向量（调用 _build_embedding 设定的模型）
        #   ③ 把向量 + 原文写入 storage_context → 存入 ChromaDB
        # show_progress=True 显示进度条（tqdm）
        print("[rag] 开始构建索引 …")
        self._index = VectorStoreIndex.from_documents(
            documents, transformations=[node_parser],
            storage_context=storage_context, show_progress=True,
        )

        # ── 5. 持久化索引元数据 ──
        # 把 docstore.json / index_store.json 写入 self.persist_dir
        # 下次 query 时靠这些文件恢复索引结构
        # 注意：向量数据已经在 ChromaDB（chroma_db/ 目录）里了
        if self.persist_dir:
            self._index.storage_context.persist(persist_dir=self.persist_dir)
            print("[rag] 索引持久化完成: %s" % self.persist_dir)

        print("[rag] 摄入完成 — %d 个文档已索引" % len(documents))
        return self._index

    # ── 问答 ──

    def query(self, question: str, top_k: int = 3, llm_provider: str = "none", llm_model: Optional[str] = None) -> Tuple[str, list]:
        """检索并返回 (回答文本, 来源节点列表)。"""
        index = self._ensure_index()

        llm = None
        if llm_provider != "none":
            llm = _build_llm(llm_provider, llm_model)

        if llm:
            Settings.llm = llm
            query_engine = index.as_query_engine(similarity_top_k=top_k, response_mode="compact")
            response = query_engine.query(question)
            return str(response), getattr(response, "source_nodes", [])
        else:
            retriever = index.as_retriever(similarity_top_k=top_k)
            nodes = retriever.retrieve(question)
            chunks = [n.node.get_content() for n in nodes]
            answer = "\n\n---\n\n".join(chunks) if chunks else "（未找到相关片段）"
            return answer, nodes

    # ── 交互模式 ──

    def interactive(self):
        print("进入交互问答模式（输入 quit 退出）")
        while True:
            try:
                q = input("\n  ❓ 请输入问题: ").strip()
                if q.lower() in ("quit", "exit", "q"):
                    print("  再见！")
                    break
                if not q:
                    continue
                answer, sources = self.query(q)
                sep = "=" * 60
                print("\n  %s" % sep)
                print("  回答: %s" % answer)
                print("  %s" % sep)
                if sources:
                    print("\n  参考来源:")
                    for i, node in enumerate(sources):
                        score = getattr(node, "score", None)
                        text = node.node.get_content()[:200] if hasattr(node, "node") else str(node)[:200]
                        score_str = " [相似度 %.4f]" % score if score is not None else ""
                        print("    #%d%s: %s" % (i+1, score_str, text))
            except (KeyboardInterrupt, EOFError):
                print("\n  再见！")
                break

    def _ensure_index(self) -> VectorStoreIndex:
        if self._index is not None:
            return self._index

        persist_dir = self.persist_dir
        if not persist_dir or not os.path.isdir(persist_dir):
            raise FileNotFoundError("索引目录 '%s' 不存在，请先调用 ingest()。" % persist_dir)
        if not os.path.isfile(os.path.join(persist_dir, "docstore.json")):
            raise FileNotFoundError("目录 '%s' 中未找到索引，请先调用 ingest()。" % persist_dir)

        Settings.embed_model = _build_embedding(self.embed_provider, self.embed_model)

        db = chromadb.PersistentClient(path=os.path.join(persist_dir, "chroma_db"))
        collection = db.get_or_create_collection("rag_docs")
        vector_store = ChromaVectorStore(chroma_collection=collection)

        storage_context = StorageContext.from_defaults(vector_store=vector_store, persist_dir=persist_dir)

        self._index = VectorStoreIndex.from_documents([], storage_context=storage_context)
        print("[rag] 从磁盘加载索引: %s" % persist_dir)
        return self._index

# ═══════════════════════════════════════════════════════════════════
# 命令行接口
# ═══════════════════════════════════════════════════════════════════

def cmd_ingest(args: argparse.Namespace):
    rag = RAGPipeline(
        persist_dir=args.persist_dir,
        embed_provider=args.embed_provider,
        embed_model=args.embed_model,
    )
    rag.ingest(args.docs_dir, buffer_size=args.buffer_size, semantic_threshold=args.semantic_threshold, recursive=args.recursive)

def cmd_query(args: argparse.Namespace):
    rag = RAGPipeline(
        persist_dir=args.persist_dir,
        embed_provider=args.embed_provider,
        embed_model=args.embed_model,
    )
    answer, sources = rag.query(args.question, top_k=args.top_k, llm_provider=args.llm_provider, llm_model=args.llm_model)

    sep = "=" * 64
    print("\n%s" % sep)
    print("  问题: %s" % args.question)
    print(sep)
    print("  回答: %s" % answer)
    print(sep)
    if sources:
        print("\n  参考来源 (top-%d):" % len(sources))
        for i, node in enumerate(sources):
            score = getattr(node, "score", None)
            text = node.node.get_content()[:300] if hasattr(node, "node") else str(node)[:300]
            score_str = "  [相似度 %.4f]" % score if score is not None else ""
            print("\n  ──#%d%s──" % (i + 1, score_str))
            print("  %s" % text)
        print()

def cmd_interactive(args: argparse.Namespace):
    rag = RAGPipeline(
        persist_dir=args.persist_dir,
        embed_provider=args.embed_provider,
        embed_model=args.embed_model,
    )
    rag.interactive()

# ── CLI 参数解析 ──────────────────────────────────────────────────────

def _add_shared_args(subp: argparse.ArgumentParser):
    subp.add_argument("--embed-provider", default="local", choices=["openai", "huggingface", "local"],
                      help="嵌入模型供应商 (default: local — paraphrase-multilingual-MiniLM-L12-v2, 本地加载)")
    subp.add_argument("--embed-model", default=None, help="嵌入模型名称")
    subp.add_argument("--llm-provider", default="none", choices=["none", "dashscope", "openai", "deepseek", "ollama"],
                      help="LLM 供应商 (default: none)")
    subp.add_argument("--llm-model", default=None, help="LLM 模型名称")
    subp.add_argument("--buffer-size", type=int, default=1, help="语义切片窗口大小（句子数）(default: 1)")
    subp.add_argument("--semantic-threshold", type=int, default=95, help="语义切分阈值（百分位，越高切得越细）(default: 95)")
    subp.add_argument("--top-k", type=int, default=3, help="检索返回的 top-k 结果数 (default: 3)")
    subp.add_argument("--persist-dir", default=None, help="索引持久化目录（默认: ./rag_index）")

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="RAG 文档处理工具 — 基于 LlamaIndex",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=False)

    p = sub.add_parser("ingest", help="加载文档并构建索引")
    p.add_argument("docs_dir", help="文档目录路径")
    p.add_argument("--recursive", "-r", action="store_true", help="递归扫描子目录")
    _add_shared_args(p)
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("query", help="对已构建的索引执行问答")
    p.add_argument("question", help="问题文本")
    _add_shared_args(p)
    p.set_defaults(func=cmd_query)

    p = sub.add_parser("interactive", help="交互式问答模式")
    _add_shared_args(p)
    p.set_defaults(func=cmd_interactive)

    return parser

# ── 入口 ──────────────────────────────────────────────────────────────

def main():
    parser = _build_parser()
    args = parser.parse_args()

    # 无参数且 ./data 存在时，默认 ingest + 交互模式
    if args.command is None:
        persist_dir = "./rag_index"
        data_dir = "./data"
        if os.path.isdir(data_dir):
            has_files = any(
                f.endswith((".docx", ".pdf", ".txt", ".md", ".csv", ".html", ".ppt", ".pptx"))
                for f in os.listdir(data_dir)
            )
            if has_files:
                print("[rag] 自动模式: ingest ./data → query")
                rag = RAGPipeline(persist_dir=persist_dir)
                rag.ingest(data_dir)
                rag.interactive()
            else:
                print("[rag] ./data 目录中无可处理的文档")
                parser.print_help()
        else:
            print("[rag] ./data 目录不存在，请运行: python rag_processor.py ingest <文档目录>")
            parser.print_help()
        sys.exit(0)

    if args.persist_dir is None:
        args.persist_dir = "./rag_index"
    args.func(args)

if __name__ == "__main__":
    main()
