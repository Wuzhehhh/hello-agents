"""真正的 RAG 演示：用语义嵌入（Embedding）做检索。

与玩具版（test_rag_toy.py）的区别：
- 玩具版用「词袋模型」，只能靠字面重叠判断相似；
- 本文件用 sentence-transformers 的语义嵌入模型，
  能把「意思相近但用词完全不同」的句子识别为相似。

这是生产级 RAG 检索的真正原理。

依赖：sentence-transformers（已安装）
首次运行会自动下载模型（约 100MB），请保持联网。
运行：python -m examples.test_rag_embedding
"""

import os

# 关键：强制离线模式，避免每次运行都联网访问 HuggingFace（国内常不通）。
# 模型已经缓存到本地，离线模式直接读取缓存，点运行即可跑通。
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from typing import List

from sentence_transformers import SentenceTransformer, util


# 模型名：多语言 MiniLM，支持中英文，体积小、速度快，适合本地演示
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"


def main() -> None:
    print("正在加载语义嵌入模型（首次会下载，请稍候）...")
    model = SentenceTransformer(MODEL_NAME)

    # 模拟知识库：4 条互不相关的信息（中英混合）
    knowledge_base = [
        "the cat sleeps on the sofa",
        "员工每年享有五天带薪年假",
        "Python is a programming language",
        "今天天气晴朗，适合出门散步",
        "乔布斯去世时是56岁了",
    ]

    print("\n知识库里的 4 句话：")
    for i, doc in enumerate(knowledge_base, 1):
        print(f"  {i}. {doc}")
    print()

    # 把知识库一次性编码成向量（这就是 RAG 的「入库」动作）
    doc_embeddings = model.encode(knowledge_base, convert_to_tensor=True)

    # 三个「问题」——注意它们和知识库【字面完全不同】，但语义相近
    queries = [
        "我一年能放几天假？",           # 语义对应「五天带薪年假」，但一个词都对不上
        "那只猫正躺在沙发上休息",        # 语义对应「cat sleeps on sofa」
        "乔布斯去世时多少岁？",        # 语义对应「Python programming language」
    ]

    for q in queries:
        print("=" * 55)
        print(f"问题：{q}")
        # 把问题也编码成向量（RAG 的「查询」动作）
        q_embedding = model.encode(q, convert_to_tensor=True)

        # 计算问题向量和每条知识向量的余弦相似度
        scores = util.cos_sim(q_embedding, doc_embeddings)[0]

        # 排序取前 3
        ranked = sorted(
            zip(knowledge_base, scores.tolist()), key=lambda x: x[1], reverse=True
        )
        for doc, score in ranked[:3]:
            bar = "█" * int(score * 40)
            print(f"  相似度 {score:.3f} {bar}")
            print(f"    → {doc}")
        print()


if __name__ == "__main__":
    main()
