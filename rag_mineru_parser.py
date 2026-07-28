#!/usr/bin/env python3
"""
RAG MinerU 解析处理器 — 使用 MinerU 引擎解析文档（PDF / Office / HTML 等）

使用方式:
  python rag_mineru_parser.py ingest ./docs
  python rag_mineru_parser.py query "问题"
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import tempfile
from typing import Any, List, Optional, Tuple

from llama_index.core import (
    Settings,
    StorageContext,
    VectorStoreIndex,
)
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from docx import Document as DocxDoc

import chromadb
import pypdf


# ── 本地嵌入模型路径（通过环境变量 LOCAL_EMBED_MODEL_PATH 配置） ──
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("rag")


# ── MinerU 解析引擎（懒加载） ──────────────────────────────────────

_MINERU_AVAILABLE = False

def _ensure_tempdir():
    for d in [os.path.join(os.getcwd(), ".rag_tmp"), "/private/tmp", "/tmp"]:
        if os.path.isdir(d) and os.access(d, os.W_OK):
            return d
        try:
            os.makedirs(d, exist_ok=True)
            return d
        except (OSError, PermissionError):
            continue
    return os.getcwd()

def _import_mineru():
    global _MINERU_AVAILABLE
    tmpdir = _ensure_tempdir()
    if tmpdir:
        os.environ["TMPDIR"] = tmpdir
        tempfile.tempdir = tmpdir
    try:
        from mineru.cli.client import create_task
        global _mineru_create_task
        _mineru_create_task = create_task
        _MINERU_AVAILABLE = True
        print("[rag] MinerU 解析引擎就绪")
        return True
    except Exception as e:
        print("[rag] MinerU 不可用: %s, 回退到 python-docx" % e)
        return False


# ── 嵌入模型工厂 ──────────────────────────────────────────────────────

class LocalHFEmbedding(BaseEmbedding):
    def __init__(self, model_name: str, **kwargs):
        super().__init__(**kwargs)
        from sentence_transformers import SentenceTransformer
        self._model = SentenceTransformer(model_name)

    def _get_text_embedding(self, text: str) -> List[float]:
        return self._model.encode(text).tolist()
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
    "huggingface": (HuggingFaceEmbedding, {"model_name": "BAAI/bge-small-zh-v1.5"}),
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
        return cls(**kwargs)
    except Exception:
        print("[rag] LLM provider '%s' 不可用" % provider)
        return None


# ── 向量存储工厂 ──────────────────────────────────────────────────────

def _build_vector_store(persist_dir: Optional[str]):
    if persist_dir is None:
        print("[rag] 向量存储: 内存模式")
        return None
    os.makedirs(persist_dir, exist_ok=True)
    chroma_path = os.path.join(persist_dir, "chroma_db")
    print("[rag] 向量存储: ChromaDB（→ %s）" % chroma_path)
    db = chromadb.PersistentClient(path=chroma_path)
    collection = db.get_or_create_collection("rag_docs")
    return ChromaVectorStore(chroma_collection=collection)


# ═══════════════════════════════════════════════════════════════════
# RAGPipeline
# ═══════════════════════════════════════════════════════════════════

class RAGPipeline:
    """RAG 工作流封装，支持 MinerU / python-docx 两种解析。"""

    def __init__(self, persist_dir: str = "./rag_mineru_index",
                 embed_provider: str = "local", embed_model: Optional[str] = None):
        self.persist_dir = persist_dir
        self.embed_provider = embed_provider
        self.embed_model = embed_model
        self._index: Optional[VectorStoreIndex] = None
        _import_mineru()

    # ── 文档解析 ──

    def _parse_file(self, fp: str) -> str:
        """解析单个文件，返回文本内容。优先使用 MinerU，回退 python-docx。"""
        ext = os.path.splitext(fp)[1].lower()
        mineru_exts = {".pdf", ".docx", ".pptx", ".xlsx", ".html", ".txt", ".md"}

        if _MINERU_AVAILABLE and ext in mineru_exts:
            output_dir = os.path.join(os.path.dirname(fp), ".mineru_output")
            os.makedirs(output_dir, exist_ok=True)
            print("[rag] MinerU 解析: %s" % fp)
            result = _mineru_create_task(pdf_path=fp, output_dir=output_dir)
            text = result.get("content") or result.get("content_md") or result.get("markdown") or ""
            if isinstance(text, bytes):
                text = text.decode("utf-8")
            print("[rag] 解析完成: %d 字符" % len(text))
            return text

        if ext == ".pdf":
            reader = pypdf.PdfReader(fp)
            pages = []
            for page in reader.pages:
                t = page.extract_text()
                if t.strip():
                    pages.append(t.strip())
            return "\n\n".join(pages)

        if ext == ".docx":
            docx = DocxDoc(fp)
            parts = [p.text.strip() for p in docx.paragraphs if p.text.strip()]
            for table in docx.tables:
                for row in table.rows:
                    cells = [c.text.strip() for c in row.cells if c.text.strip()]
                    if cells:
                        parts.append(" | ".join(cells))
            return "\n".join(parts)

        raise ValueError("不支持的文件格式: %s" % ext)

    def ingest(self, docs_dir: str, chunk_size: int = 512,
               chunk_overlap: int = 128, recursive: bool = True) -> VectorStoreIndex:
        """加载文档目录 → 解析 → 切片 → 嵌入 → 构建索引。"""
        if not os.path.isdir(docs_dir):
            raise FileNotFoundError("文档目录不存在: %s" % docs_dir)
        print("[rag] 加载文档: %s" % docs_dir)

        all_files = []
        for root, dirs, files in os.walk(docs_dir):
            if not recursive and root != docs_dir:
                break
            for f in files:
                all_files.append(os.path.join(root, f))

        from llama_index.core import Document
        documents = []
        for fp in all_files:
            try:
                text = self._parse_file(fp)
                doc = Document(text=text)
                doc.metadata["source"] = os.path.basename(fp)
                documents.append(doc)
            except Exception as e:
                print("[rag] 跳过 %s: %s" % (fp, e))

        print("[rag] 共加载 %d 个文档" % len(documents))
        if not documents:
            raise ValueError("没有找到可处理的文档")

        Settings.embed_model = _build_embedding(self.embed_provider, self.embed_model)
        Settings.chunk_size = chunk_size
        Settings.chunk_overlap = chunk_overlap

        node_parser = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        print("[rag] 切片: chunk_size=%d, overlap=%d" % (chunk_size, chunk_overlap))

        vector_store = _build_vector_store(self.persist_dir)
        sc = StorageContext.from_defaults(vector_store=vector_store) if vector_store else None

        print("[rag] 开始构建索引 …")
        self._index = VectorStoreIndex.from_documents(
            documents, transformations=[node_parser],
            storage_context=sc, show_progress=True,
        )
        if self.persist_dir:
            self._index.storage_context.persist(persist_dir=self.persist_dir)
            print("[rag] 索引持久化完成: %s" % self.persist_dir)

        print("[rag] 摄入完成 — %d 个文档" % len(documents))
        return self._index

    def query(self, question: str, top_k: int = 3,
              llm_provider: str = "none", llm_model: Optional[str] = None) -> Tuple[str, list]:
        index = self._ensure_index()
        llm = None
        if llm_provider != "none":
            llm = _build_llm(llm_provider, llm_model)
        if llm:
            Settings.llm = llm
            qe = index.as_query_engine(similarity_top_k=top_k, response_mode="compact")
            resp = qe.query(question)
            return str(resp), getattr(resp, "source_nodes", [])
        else:
            retriever = index.as_retriever(similarity_top_k=top_k)
            nodes = retriever.retrieve(question)
            chunks = [n.node.get_content() for n in nodes]
            return "\n\n---\n\n".join(chunks) if chunks else "（未找到）", nodes

    def interactive(self):
        print("进入交互问答模式（输入 quit 退出）")
        while True:
            try:
                q = input("\n  ❓ 请输入问题: ").strip()
                if q.lower() in ("quit", "exit", "q"):
                    break
                if not q:
                    continue
                ans, sources = self.query(q)
                print("\n  %s" % ("=" * 60))
                print("  %s" % ans)
                if sources:
                    print("\n  来源:")
                    for i, s in enumerate(sources):
                        score = getattr(s, "score", None)
                        txt = s.node.get_content()[:200] if hasattr(s, "node") else str(s)[:200]
                        score_s = " [%.4f]" % score if score is not None else ""
                        print("    #%d%s: %s" % (i+1, score_s, txt.replace("\n", " ")))
            except (KeyboardInterrupt, EOFError):
                break

    def _ensure_index(self) -> VectorStoreIndex:
        if self._index is not None:
            return self._index
        if not self.persist_dir or not os.path.isdir(self.persist_dir):
            raise FileNotFoundError("索引目录不存在")
        chroma_dir = os.path.join(self.persist_dir, "chroma_db")
        if not os.path.isfile(os.path.join(self.persist_dir, "docstore.json")):
            raise FileNotFoundError("目录中无索引文件 docstore.json")
        if not os.path.isfile(os.path.join(chroma_dir, "chroma.sqlite3")):
            raise FileNotFoundError("向量数据库文件丢失（chroma.sqlite3），请重新 ingest")
        Settings.embed_model = _build_embedding(self.embed_provider, self.embed_model)
        db = chromadb.PersistentClient(path=chroma_dir)
        vs = ChromaVectorStore(chroma_collection=db.get_or_create_collection("rag_docs"))
        sc = StorageContext.from_defaults(vector_store=vs, persist_dir=self.persist_dir)
        self._index = VectorStoreIndex.from_documents([], storage_context=sc)
        print("[rag] 从磁盘加载索引: %s" % self.persist_dir)
        return self._index


# ═══════════════════════════════════════════════════════════════════
# 命令行
# ═══════════════════════════════════════════════════════════════════

def cmd_ingest(args):
    RAGPipeline(persist_dir=args.persist_dir).ingest(
        args.docs_dir, chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap, recursive=args.recursive)

def cmd_query(args):
    rag = RAGPipeline(persist_dir=args.persist_dir)
    ans, sources = rag.query(args.question, top_k=args.top_k,
                             llm_provider=args.llm_provider, llm_model=args.llm_model)
    sep = "=" * 64
    print("\n%s\n  问题: %s\n%s\n  回答: %s\n%s" % (sep, args.question, sep, ans, sep))
    if sources:
        print("\n  来源 (top-%d):" % len(sources))
        for i, s in enumerate(sources):
            score = getattr(s, "score", None)
            txt = s.node.get_content()[:300] if hasattr(s, "node") else str(s)[:300]
            score_s = "  [%.4f]" % score if score is not None else ""
            print("\n  ──#%d%s──\n  %s" % (i+1, score_s, txt))

def cmd_interactive(args):
    RAGPipeline(persist_dir=args.persist_dir).interactive()


def _add_shared_args(subp):
    subp.add_argument("--embed-provider", default="local", choices=["openai", "huggingface", "local"])
    subp.add_argument("--llm-provider", default="none", choices=["none", "dashscope", "openai", "deepseek", "ollama"])
    subp.add_argument("--chunk-size", type=int, default=512)
    subp.add_argument("--chunk-overlap", type=int, default=128)
    subp.add_argument("--top-k", type=int, default=3)
    subp.add_argument("--persist-dir", default=None)


def _build_parser():
    p = argparse.ArgumentParser(description="RAG MinerU 解析处理器")
    sub = p.add_subparsers(dest="command", required=False)
    sp = sub.add_parser("ingest", help="加载文档并构建索引")
    sp.add_argument("docs_dir")
    sp.add_argument("--recursive", "-r", action="store_true")
    _add_shared_args(sp)
    sp.set_defaults(func=cmd_ingest)
    sp = sub.add_parser("query", help="问答")
    sp.add_argument("question")
    _add_shared_args(sp)
    sp.set_defaults(func=cmd_query)
    sp = sub.add_parser("interactive", help="交互模式")
    _add_shared_args(sp)
    sp.set_defaults(func=cmd_interactive)
    return p


def main():
    parser = _build_parser()
    args = parser.parse_args()
    if args.command is None:
        args.persist_dir = "./rag_mineru_index"
        rag = RAGPipeline(persist_dir=args.persist_dir)
        # 检查索引是否完整
        try:
            rag._ensure_index()
        except FileNotFoundError:
            # 索引损坏或不存在 → 尝试从 ./data 自动重建
            if os.path.isdir("./data"):
                print("[rag] 索引缺失，自动从 ./data 重建 …")
                rag.ingest("./data")
            else:
                print("[rag] ./data 目录不存在，无法自动建索引")
                parser.print_help()
                sys.exit(0)
        # 进入交互问答
        print("[rag] 进入交互问答模式")
        rag.interactive()
        sys.exit(0)
    if args.persist_dir is None:
        args.persist_dir = "./rag_mineru_index"
    args.func(args)


if __name__ == "__main__":
    main()
