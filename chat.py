#!/usr/bin/env python3
"""
控制台问答 — 从已有索引加载，循环读入问题。

用法:
  python chat.py
  python chat.py --persist-dir ./my_index
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag_processor import RAGPipeline


def main():
    parser = argparse.ArgumentParser(description="RAG 控制台问答")
    parser.add_argument("--persist-dir", default="./data_index", help="索引目录 (default: ./data_index)")
    parser.add_argument("--embed-provider", default="local", choices=["local", "openai", "huggingface"])
    parser.add_argument("--llm-provider", default="none", choices=["none", "dashscope", "openai", "deepseek", "ollama"])
    parser.add_argument("--llm-model", default=None)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    rag = RAGPipeline(
        persist_dir=args.persist_dir,
        embed_provider=args.embed_provider,
    )

    # 预加载索引，验证路径有效
    try:
        rag._ensure_index()
    except FileNotFoundError as e:
        print(f"❌ {e}")
        sys.exit(1)

    print(f"\n{'=' * 50}")
    print(f"  RAG 问答控制台")
    print(f"  索引: {os.path.abspath(args.persist_dir)}")
    print(f"  模式: {'纯检索' if args.llm_provider == 'none' else f'LLM ({args.llm_provider})'}")
    print(f"  输入问题，或输入 quit / exit / q 退出")
    print(f"{'=' * 50}\n")

    while True:
        try:
            q = input("❓ ").strip()
            if q.lower() in ("quit", "exit", "q"):
                print("再见！")
                break
            if not q:
                continue

            answer, sources = rag.query(q, top_k=args.top_k, llm_provider=args.llm_provider, llm_model=args.llm_model)

            sep = "-" * 50
            print(f"\n  {answer}")
            print(f"  {sep}\n")

        except (KeyboardInterrupt, EOFError):
            print("\n再见！")
            break


if __name__ == "__main__":
    main()
