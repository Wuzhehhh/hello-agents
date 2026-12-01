"""玩具版 RAG：零依赖，手写「文本 → 向量 → 相似度检索」。

目的：不追求生产可用，只为了让你亲眼看懂 RAG 的底层原理——
「意思相近的两句话，向量距离真的更近」。

用到的知识：
1. 词袋模型（Bag-of-Words）：把一句话转成一个「每个词出现次数」的向量
2. 余弦相似度（Cosine Similarity）：衡量两个向量的「方向」有多接近，
   值越接近 1 表示越相似（0 表示无关，-1 表示完全相反）

本文件只用 Python 标准库，不需要安装任何第三方包。
运行：python -m examples.test_rag_toy
"""

import math
from typing import List, Dict


# ---------- 第 1 步：把一段文本切成「词」 ----------

def tokenize(text: str) -> List[str]:
    """把文本按空格切成小写单词列表。

    这是最粗糙的分词（英文按空格分就行），中文更复杂，
    这里为了演示原理，先用英文示例。
    """
    return text.lower().split()


# ---------- 第 2 步：建立整个语料的「词典」 ----------

def build_vocab(all_texts: List[str]) -> List[str]:
    """收集所有文本里出现过的词，去重后作为「词典」。

    词典的长度 = 向量的维度。比如整个知识库只有 100 个不同的词，
    那么每个句子就会变成一个 100 维的向量。
    """
    vocab = set()
    for text in all_texts:
        for word in tokenize(text):
            vocab.add(word)
    return sorted(vocab)


# ---------- 第 3 步：把一句话转成向量（词袋模型） ----------

def text_to_vector(text: str, vocab: List[str]) -> List[float]:
    """把文本转成「词频向量」。

    向量第 i 位 = 词典第 i 个词在这句话里出现了几次。
    例如词典是 ["a", "cat", "is", "this"]，
    句子 "this is a cat" 就变成 [1, 1, 1, 1]。
    """
    words = tokenize(text)
    word_count: Dict[str, int] = {}
    for w in words:
        word_count[w] = word_count.get(w, 0) + 1
    return [float(word_count.get(word, 0)) for word in vocab]


# ---------- 第 4 步：算两个向量的余弦相似度 ----------

def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """计算两个向量的余弦相似度，范围 [-1, 1]，越接近 1 越相似。

    公式：cos = (A·B) / (|A| * |B|)
    如果某个向量全是 0（句子跟词典完全没交集），返回 0。
    """
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


# ---------- 第 5 步：检索——找知识库里最像的句子 ----------

def retrieve(query: str, knowledge: List[str], top_k: int = 2):
    """给定问题，从知识库里找出最相似的 top_k 条，返回 (句子, 相似度)。"""
    vocab = build_vocab(knowledge + [query])
    query_vec = text_to_vector(query, vocab)
    scored = []
    for doc in knowledge:
        doc_vec = text_to_vector(doc, vocab)
        score = cosine_similarity(query_vec, doc_vec)
        scored.append((doc, score))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


# ---------- 演示 ----------

def main() -> None:
    # 模拟一个「知识库」，里面有 4 条互不相关的信息
    knowledge_base = [
        "the cat sleeps on the sofa",
        "annual leave is five days per year",
        "python is a programming language",
        "the weather is sunny today",
    ]

    print("知识库里的 4 句话：")
    for i, doc in enumerate(knowledge_base, 1):
        print(f"  {i}. {doc}")
    print()

    # 三个不同的「问题」，看检索结果
    queries = [
        "how many days of vacation do i get",
        "the cat is resting on the couch",
        "what language can i write programs in",
    ]

    for q in queries:
        print("=" * 50)
        print(f"问题：{q}")
        results = retrieve(q, knowledge_base, top_k=2)
        for doc, score in results:
            bar = "█" * int(score * 40)
            print(f"  相似度 {score:.3f} {bar}")
            print(f"    → {doc}")
        print()


if __name__ == "__main__":
    main()
