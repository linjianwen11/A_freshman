from argparse import ArgumentParser
import os
from pathlib import Path
from day02_langchain import create_chat_model

MODEL_NAME = "BAAI/bge-small-zh-v1.5"
LOCAL_MODEL = Path.home() / "Library" / "Caches" / "agent-guide" / "bge-small-zh-v1.5"
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："
DEFAULT_QUESTION = "签收后多久能退货？"


def main() -> None:
    parser = ArgumentParser(description="AgentGuide 第 4 天：向量化与 FAISS 检索")
    parser.add_argument("questions", nargs="*", help="要检索的问题，可以一次传入多个")
    args = parser.parse_args()
    questions = [question.strip() for question in (args.questions or [DEFAULT_QUESTION])]
    if any(not question for question in questions):
        parser.error("请输入非空问题。")

    # 在原生计算库加载之前设置线程数。练习数据很小，用单线程即可。
    os.environ["OMP_NUM_THREADS"] = "1"
    from sentence_transformers import SentenceTransformer

    from day03_rag import SAMPLE_DOCUMENT, load_chunks
    from day04_faiss import search

    _, chunks = load_chunks(SAMPLE_DOCUMENT)
    passages = [text for _, text in chunks]
    if not passages:
        parser.exit(1, "手册没有可检索的文本。\n")

    model_source = str(LOCAL_MODEL) if LOCAL_MODEL.is_dir() else MODEL_NAME
    model = SentenceTransformer(
        model_source,
        device="cpu",
        token=False,
        model_kwargs={"use_safetensors": True},
    )

    # 每个文本块变成一个向量，位置与 passages 中的原文一一对应。
    passage_vectors = model.encode(passages, normalize_embeddings=True, show_progress_bar=False)
    count, dimension = passage_vectors.shape
    print(f"{SAMPLE_DOCUMENT.name} · {count} 个向量 · 每个向量 {dimension} 维")
    print(passage_vectors.shape)

    scores, positions = search(model, passage_vectors, questions, QUERY_PREFIX)

    llm = create_chat_model()
    for question, question_scores, question_positions in zip(questions, scores, positions, strict=True):
        print(f"\n问题：{question}")
        context = "\n\n".join(
            passages[position]
            for position in question_positions
        )
        print(f"检索到的上下文：\n{context}")
        prompt = f"""
        你是一个智能售后助手。
        请仅根据以下参考资料回答用户的问题。
        如果资料中没有答案，请回答不知道。

        参考资料：
        {context}

        用户问题：
        {question}
        """

        print(prompt)
        response = llm.invoke(prompt)
        print("deepseeker 回答：")
        print(response.text)
        for rank, (score, position) in enumerate(zip(question_scores, question_positions, strict=True), 1):
            print(f"\n第 {rank} 名 · 原文第 {position + 1} 块 · 相似度 {score:.3f}")
            print(passages[position])


if __name__ == "__main__":
    main()
