"""知识库检索工具：把「语义检索」包装成一个 Tool，供 Agent 调用。

这是 RAG 与 Agent 结合的关键：把「查资料」这件事，做成一个工具。
Agent 遇到不知道的问题时，会主动调用本工具去知识库检索，
再把检索到的资料喂回给模型，让它「有据可查」地回答。

实现原理（就是我们今天学的东西）：
1. 用 sentence-transformers 把知识库所有句子预先编码成向量（入库）
2. 收到问题时，把问题也编码成向量（查询）
3. 用余弦相似度找出最相关的几条（检索）
4. 把检索结果返回给 Agent

依赖：sentence-transformers（已安装）
首次加载模型需要联网或走镜像，之后可离线。
"""

from typing import List, Optional

from sentence_transformers import SentenceTransformer, util

from hello_agents.tools.base import Tool


class KnowledgeBaseTool(Tool):
    """语义检索知识库的工具。"""

    name = "search_knowledge_base"
    description = (
        "在知识库里检索与问题最相关的资料。"
        "当你不确定某个问题的答案、需要查阅资料时，调用此工具。"
        "输入要检索的问题文本，返回知识库里最相关的几条信息。"
    )

    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "要检索的问题或关键词",
            }
        },
        "required": ["query"],
    }

    def __init__(
        self,
        knowledge: List[str],
        model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
        top_k: int = 2,
    ):
        """初始化知识库工具。

        Args:
            knowledge: 知识库内容（字符串列表）
            model_name: 嵌入模型名
            top_k: 每次检索返回最相关的几条
        """
        self.knowledge = knowledge
        self.top_k = top_k

        # 加载嵌入模型，并把知识库预先编码成向量（这就是「入库」动作）
        self.model = SentenceTransformer(model_name)
        self.doc_embeddings = self.model.encode(
            knowledge, convert_to_tensor=True
        )

    def run(self, query: str) -> str:
        """检索知识库，返回最相关的几条资料（拼成一段文本）。"""
        if not self.knowledge:
            return "知识库为空，没有可检索的内容。"

        # 把问题编码成向量（「查询」动作）
        q_embedding = self.model.encode(query, convert_to_tensor=True)

        # 计算问题与每条知识的相似度（「检索」动作）
        scores = util.cos_sim(q_embedding, self.doc_embeddings)[0]

        # 按相似度排序，取前 top_k 条
        ranked = sorted(
            zip(self.knowledge, scores.tolist()),
            key=lambda x: x[1],
            reverse=True,
        )[: self.top_k]

        # 拼成一段可读文本返回给 Agent
        lines = []
        for doc, score in ranked:
            lines.append(f"[相似度 {score:.2f}] {doc}")
        return "\n".join(lines)
