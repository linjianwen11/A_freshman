from argparse import ArgumentParser
from pathlib import Path

from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter

SAMPLE_DOCUMENT = Path(__file__).with_name("day03_sample.md")
DEFAULT_CHUNK_SIZE = 60
DEFAULT_CHUNK_OVERLAP = 20


def load_chunks(
    path: Path,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> tuple[int, list[tuple[str | None, str]]]:
    # 加载器提取正文，分块器优先保留完整的句子。
    documents = SimpleDirectoryReader(input_files=[path], raise_on_error=True).load_data()
    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = []
    for document in documents:
        if document.text.strip():
            page = document.metadata.get("page_label")
            chunks.extend((page, text) for text in splitter.split_text(document.text))
    return len(documents), chunks


def main() -> None:
    parser = ArgumentParser(description="AgentGuide 第 3 天：加载文档和文本分块")
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=SAMPLE_DOCUMENT,
        help="Markdown 或带文字层的 PDF，默认使用随附的 Markdown",
    )
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, help="每块的目标 token 上限")
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP, help="相邻块的重叠 token 上限")
    args = parser.parse_args()

    if not args.path.is_file() or args.path.suffix.lower() not in {".md", ".pdf"}:
        parser.error("请指定一个存在的 .md 或 .pdf 文件。")
    if not 0 <= args.chunk_overlap < args.chunk_size:
        parser.error("分块参数需要满足 0 <= chunk-overlap < chunk-size。")

    document_count, chunks = load_chunks(args.path, args.chunk_size, args.chunk_overlap)

    if not chunks:
        parser.exit(1, "文档中没有提取到文本。扫描版 PDF 可以先做 OCR。\n")

    print(f"来源 {args.path.name} · {document_count} 个 Document · {len(chunks)} 个 chunk")
    print(f"chunk_size={args.chunk_size}，chunk_overlap={args.chunk_overlap}（单位 token）")

    for index, (page, text) in enumerate(chunks, start=1):
        source = f"（第 {page} 页）" if page is not None else ""
        print(f"\n--- 第 {index} 块{source} ---")
        print(text)


if __name__ == "__main__":
    main()
