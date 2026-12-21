# 导入依赖
from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter
from pathlib import Path
import os
os.environ["OMP_NUM_THREADS"] = "1"  # 设置线程数为1，避免多线程导致的性能问题
from sentence_transformers import SentenceTransformer
import faiss
from day02_langchain import create_chat_model

#导入数据
SAMPLE_DOCUMENT = Path(__file__).with_name("day03_sample.md")
#定义数据的切割
DEFAULT_CHUNK_SIZE = 60
DEFAULT_CHUNK_OVERLAP = 20

# 读取数据，切块
def load_chunks(
        path: Path,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> tuple[int, list[tuple[str | None, str]]]:
    # 加载器提取正文，分块器优先保留完整的句子。
    documents = SimpleDirectoryReader(input_files = [path], raise_on_error = True).load_data()
    spiltter = SentenceSplitter(chunk_size = chunk_size, chunk_overlap = chunk_overlap)
    chunks = []
    for document in documents:
        text = document.text
        if not text or not text.strip():
            continue
        page = document.metadata.get("page_label")
        chunks.extend((page, chunk) for chunk in spiltter.split_text(text))
    return len(chunks), chunks


# 加载embedding模型
def load_embedding_model():
    # 加载模型
    model_path = Path.home() / "Library/Caches/agent-guide/bge-small-zh-v1.5"
    model_source = str(model_path) if model_path.is_dir() else "BAAI/bge-small-zh-v1.5"
    model = SentenceTransformer(
        model_source,
        device="cpu",
        token=False,
        model_kwargs={"use_safetensors": True},
    )
    return model

# 文档向量化
def embed_passages(model, passages):
    passages_vectors = model.encode(passages, normalize_embeddings=True, show_progress_bar=False)
    return passages_vectors
# 创建 FASISS索引
def build_index(vectors):
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index

# 问题向量化
def embed_query(model, question):
    query_vector = model.encode([question], normalize_embeddings=True, show_progress_bar=False)
    return query_vector
# 检索 top-k
def search(index, query_vector, top_k=3):
    scores, positions = index.search(query_vector, top_k)
    return scores, positions
# 相似度过滤
def filter_passages(scores, positions, passages, threshold=0.5):
    context = []
    for score, position in zip(scores[0], positions[0]):
        if score >= threshold:
            context.append(passages[position])
    return context
# 构建大模型prompt
def build_prompt(question, context):
    context_text = "\n\n".join(context)
    prompt = f"""
    你是一个智能售后助手。
    请仅根据以下参考资料回答用户的问题。
    如果参考资料不足以回答问题，请明确说明不知道，不要编造答案。
    用户问题：{question}
    参考资料：
    {context_text}
    """
    return prompt
# 调用大模型生成答案
def generate_answer(llm, prompt):
    response = llm.invoke(prompt)
    return response

def main():
    # 加载数据
    _, chunks = load_chunks(SAMPLE_DOCUMENT)    
    passages = [text for _, text in chunks]
    model = load_embedding_model()
    vectors = embed_passages(model, passages)
    index = build_index(vectors)
    input_question = input("请输入您的问题：")
    if not input_question.strip():
        print("问题不能为空，请重新输入。")
        return
    query_vector = embed_query(model, input_question)
    print(query_vector.shape)
    scores, positions = search(index, query_vector)
    print(f"检索到的相似度分数：{scores}", f"检索到的文本位置：{positions}")
    context = filter_passages(scores, positions, passages)
    print(f"检索到的上下文：\n{context}")
    if not context:
        print("没有找到相关内容。")
        return
    prompt = build_prompt(input_question, context)
    llm = create_chat_model()
    answer = generate_answer(llm, prompt)
    print("大模型回答：")
    print(answer.text)
if __name__ == "__main__":
    main()


