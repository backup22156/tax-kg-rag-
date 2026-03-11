import os
import certifi
from dotenv import load_dotenv

from langchain_neo4j import Neo4jGraph
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

from law_kg.load_vectorstore import get_vectorstore

def load_graph(refresh_schema=True):
    load_dotenv()
    os.environ["SSL_CERT_FILE"] = certifi.where()

    graph = Neo4jGraph(
        url=os.getenv("NEO4J_URI"),
        username=os.getenv("NEO4J_USERNAME"),
        password=os.getenv("NEO4J_PASSWORD"),
        database=os.getenv("NEO4J_DATABASE"),
        enhanced_schema=True,
        refresh_schema=refresh_schema
    )
    return graph


class KG_RAG:
    def __init__(self, question, vectorstore=get_vectorstore(), initial_k=5, top_k=20):
        self.question = question
        self.vectorstore = vectorstore
        self.graph_db = load_graph()
        self.llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
        self.initial_k = initial_k
        self.top_k = top_k

    def vector_retrieval(self):
        docs = self.vectorstore.similarity_search(self.question, self.initial_k)

        docs_id = []
        for doc in docs:
            docs_id.append(doc.metadata['id'])

        if not docs_id:
            return {
                "question": self.question,
                "result": "관련 법률 조항을 찾을 수 없습니다.",
                "intermediate_steps": []
            }

        return docs_id

    def expand_context(self, docs_id):
        query = """
        MATCH (n:임베딩_라벨)
        WHERE n.id in $docs_id

        OPTIONAL MATCH p1 = (n)-[:CONTAINS*1..3]-(related1:임베딩_라벨)
        WHERE n <> related1

        OPTIONAL MATCH p2 = (n)-[:NEXT_TO*1..2]-(related2:임베딩_라벨)
        WHERE n <> related2

        OPTIONAL MATCH p3 = (n)<-[:CONTAINS*1..3]-(parent:조문)
        WHERE n <> parent

        WITH
            COLLECT({node:n, hop:0}) +
            COLLECT({node:related1, hop: length(p1)}) + 
            COLLECT({node:related2, hop: length(p2)}) +
            COLLECT({node:parent, hop: length(p3)}) as rel

        UNWIND rel as r
        WITH r.node as n, min(r.hop) as min_hop
        RETURN DISTINCT n.id as id, labels(n), n.content as content, min_hop
        ORDER BY min_hop
        LIMIT $top_k
        """

        graph_results = self.graph_db.query(query, {"docs_id": docs_id, "top_k": self.top_k})

        context = ""
        for result in graph_results:
            context += f"{result['id']}\n거리: {result['min_hop']}\n내용: {result['content']}\n\n"

        return context, graph_results

    def generate_answer(self, context, graph_results):

        kg_template = """
        너는 세법 전문가야. 아래 문맥을 근거로 질문에 답변해.
        문맥은 법률 조문 간 관계를 나타내는 지식 그래프에서 추출됐어. 이 정보를 활용해 더 정확하고 포괄적인 답변을 제공해.

        [규칙]
        1. 문맥이 질문에 대한 답변 근거를 제공하지 못하면, "제공된 자료에서 관련 내용을 찾을 수 없습니다"로 답해.
        2. 답변시 법령의 예외 조항이나 단서 조항(다만, ~의 경우 등)이 있는지 확인해서 반영해. 예외 조항(부정)이 원칙 조항(긍정)보다 우선하는지 판단해
        3. 답변시 두괄식으로 결론 제시하고 출처(ex. 제7조 2항)와 함께 근거를 설명해.

        [문맥]
        {context}

        [질문]
        {question}
        """

        kg_prompt = PromptTemplate(template=kg_template, input_variables=["context", "question"])

        chain = kg_prompt | self.llm | StrOutputParser()

        result = chain.invoke({"context": context, "question": self.question})

        intermediate_steps = {"vector_search": [dict(line) for line in graph_results]}

        return {
            "question": self.question,
            "result": result,
            "intermediate_steps": intermediate_steps
        }
