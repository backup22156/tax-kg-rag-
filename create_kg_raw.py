import os
from dotenv import load_dotenv
import certifi
import glob
import json
from langchain_neo4j import Neo4jGraph
from langchain_neo4j.graphs.graph_document import GraphDocument, Node, Relationship
from pathlib import Path

os.environ["SSL_CERT_FILE"] = certifi.where()
load_dotenv()

class CreatLawKG:
    def __init__(self):
        self.files = glob.glob("data/*.jsonl")
        self.node_dict = {}
        self.relationships = []

        self.graph = Neo4jGraph(
            url=os.getenv("NEO4J_URI"),
            username=os.getenv("NEO4J_USERNAME"),
            password=os.getenv("NEO4J_PASSWORD"),
            database=os.getenv("NEO4J_DATABASE"),
            enhanced_schema=True,
            refresh_schema=True  
        )


    @staticmethod
    def 항_mapping(num):
        mapping = {
            "①": 1, "②": 2, "③": 3, "④": 4, "⑤": 5,
            "⑥": 6, "⑦": 7, "⑧": 8, "⑨": 9, "⑩": 10,
            "⑪": 11, "⑫": 12, "⑬": 13, "⑭": 14, "⑮": 15,
        }
        int_num = mapping.get(num)
        return int_num

    @staticmethod
    def 호_mapping(num):
        mapping = {
            "1.": 1, "2.": 2, "3.": 3, "4.": 4, "5.": 5,
            "6.": 6, "7.": 7, "8.": 8, "9.": 9, "10.": 10,
            "11.": 11, "12.": 12, "13.": 13, "14.": 14, "15.": 15
        }
        int_num = mapping.get(num)
        return int_num

    def create_knowledgegraph(self):
        #all_laws = {}
        current_law = None
        current_조문 = None
        current_항 = []
        current_호 = []
        current_목 = []

        for law in self.files:  
            with open(law, "r", encoding="utf-8") as f:
                lines = [json.loads(line) for line in f]
                law_name = lines[0]["law_name"]
                law_id = f"law_{law_name}"
                law_node = Node(
                    id = law_id,
                    type = "Law",
                    properties = {
                        "name": law_name,
                        "full_text": ""
                    }
                )
                self.node_dict[law_id] = law_node

                for line in lines:
                    조문번호 = line['조문번호']
                    조문가지번호 = line['조문가지번호']
                    조문제목 = line['조문제목']
                    level = line['level']
                    항번호 = self.항_mapping(line['항번호'])
                    호번호 = self.호_mapping(line['호번호'])
                    목번호 = line['목번호']
                    text = line['chunk_text']

                    if level == '조문내용':
                        조문_id = f"조문_{law_name}_{조문제목}"
                        if 조문_id not in self.node_dict:
                            current_조문 = Node(
                                id = 조문_id,
                                type = "조문",
                                properties = {
                                    "조문제목": 조문제목,
                                    "조문번호": 조문번호,
                                    "조문가지번호": 조문가지번호,
                                    "content": text,
                                    "full_text": text
                                }
                            )
                            self.node_dict[조문_id] = current_조문
                            self.node_dict[law_id].properties["full_text"] += text

                            self.relationships.append(
                                Relationship(
                                    source=self.node_dict[law_id],
                                    target=self.node_dict[조문_id],
                                    type="CONTAINS",
                                    properties={}
                                )
                            )

                            current_항 = []


                    if level == "항":
                        항_id = f"항_{law_name}_{조문제목}_{항번호}"
                        if 항_id not in self.node_dict:
                            current_호 = []

                            항_node = Node(
                                id=항_id,
                                type="항",
                                properties={
                                    "content": text,
                                    "number": 항번호,
                                    "full_text": text
                                }
                            )
                            self.node_dict[항_id] = 항_node
                            self.node_dict[law_id].properties["full_text"] += text
                            self.node_dict[조문_id].properties["full_text"] += text

                            self.relationships.append(
                                Relationship(
                                    source=self.node_dict[조문_id],
                                    target=self.node_dict[항_id],
                                    type = "CONTAINS",
                                    properties={}
                                )
                            )

                            if current_항:
                                self.relationships.append(
                                    Relationship(
                                        source=current_항[-1],
                                        target=self.node_dict[항_id],
                                        type="NEXT_TO",
                                        properties={}
                                    )
                                )
                            current_항.append(항_node)

                    if level == "호":
                        if 항번호 is None:
                            항번호 = "기본"
                            항_id = f"항_{law_name}_{조문제목}_{항번호}"

                            if 항_id not in self.node_dict:
                                항_node = Node(
                                    id=항_id,
                                    type="항",
                                    properties={
                                        "content": '기본',
                                        "number": 항번호,
                                        "full_text": '기본'
                                    }
                                )
                                self.node_dict[항_id] = 항_node

                                self.relationships.append(
                                    Relationship(
                                        source=self.node_dict[조문_id],
                                        target=self.node_dict[항_id],
                                        type="CONTAINS",
                                        properties={}
                                    )
                                )

                        호_id = f"호_{law_name}_{조문제목}_{항번호}_{호번호}"
                        if 호_id not in self.node_dict:
                            current_목 = []

                            호_node = Node(
                                id=호_id,
                                type="호",
                                properties={
                                    "content": text,
                                    "number": 호번호,
                                    "full_text": text
                                }
                            )
                            self.node_dict[호_id] = 호_node

                            self.node_dict[law_id].properties['full_text'] += text
                            self.node_dict[조문_id].properties['full_text'] += text
                            self.node_dict[항_id].properties['full_text'] += text

                            self.relationships.append(
                                Relationship(
                                    source=self.node_dict[항_id],
                                    target=self.node_dict[호_id],
                                    type="CONTAINS",
                                    properties={}
                                )
                            )

                            if current_호:
                                self.relationships.append(
                                    Relationship(
                                        source=current_호[-1],
                                        target=self.node_dict[호_id],
                                        type="NEXT_TO",
                                        properties={}
                                    )
                                )
                            current_호.append(호_node)

                    if level == "목":
                        if 항번호 is None:
                            항번호 = "기본"
                            항_id = f"항_{law_name}_{조문제목}_{항번호}"
                            
                            if 항_id not in self.node_dict:
                                항_node = Node(
                                    id=항_id,
                                    type="항",
                                    properties={
                                        "content": '기본',
                                        "number": 항번호,
                                        "full_text": '기본'
                                    }
                                )
                                self.node_dict[항_id] = 항_node

                                self.relationships.append(
                                    Relationship(
                                        source=self.node_dict[조문_id],
                                        target=self.node_dict[항_id],
                                        type="CONTAINS",
                                        properties={}
                                    )
                                )

                        목_id = f"목_{law_name}_{조문제목}_{항번호}_{호번호}_{목번호}"
                        if 목_id not in self.node_dict:

                            목_node = Node(
                                id=목_id,
                                type="목",
                                properties={
                                    "content": text,
                                    "number": 목번호,
                                    "full_text": text
                                }
                            )
                            self.node_dict[목_id] = 목_node

                            self.node_dict[law_id].properties['full_text'] += text
                            self.node_dict[조문_id].properties['full_text'] += text
                            self.node_dict[항_id].properties['full_text'] += text
                            self.node_dict[목_id].properties['full_text'] += text

                            self.relationships.append(
                                Relationship(
                                    source=self.node_dict[호_id],
                                    target=self.node_dict[목_id],
                                    type="CONTAINS",
                                    properties={}
                                )
                            )

                            if current_목:
                                self.relationships.append(
                                    Relationship(
                                        source=current_목[-1],
                                        target=self.node_dict[목_id],
                                        type="NEXT_TO",
                                        properties={}
                                    )
                                )
                            current_목.append(목_node)

        nodes = list(self.node_dict.values())
        graph_doc = GraphDocument(
            nodes=nodes,
            relationships=self.relationships
        )

        self.graph.add_graph_documents([graph_doc])

        print(f"총 노드 수: {len(self.node_dict)}")
        print(f"총 관계 수: {len(self.relationships)}")

        return True


def build_kg():
    builder = CreatLawKG()
    builder.create_knowledgegraph()
    return builder.graph


if __name__ == "__main__":

    graph = Neo4jGraph(
        url=os.getenv("NEO4J_URI"),
        username=os.getenv("NEO4J_USERNAME"),
        password=os.getenv("NEO4J_PASSWORD"),
        database=os.getenv("NEO4J_DATABASE"),
        enhanced_schema=True,
        refresh_schema=True  
    )

    def reset_database(graph):
        
        graph.query("MATCH (n) DETACH DELETE n")
        
        constraints = graph.query("SHOW CONSTRAINTS")
        for constraint in constraints:
            constraint_name = constraint.get("name")
            if constraint_name:
                graph.query(f"DROP CONSTRAINT {constraint_name}")
        
        indexes = graph.query("SHOW INDEXES")
        for index in indexes:
            index_name = index.get("name")
            index_type = index.get("type")
            if index_name and index_type != "CONSTRAINT":
                graph.query(f"DROP INDEX {index_name}")
        
        print("데이터베이스가 초기화되었습니다.")


    reset_database(graph)
    graph_db = build_kg()


    query_법인세_시행령 = """
    MATCH (law:Law {name: '법인세법'}), (시행령:Law {name: '법인세법 시행령'})
    MERGE (law)-[r:HAS_시행령]->(시행령)
    RETURN count(r) as relationships_created
    """

    법인세_시행령_result = graph_db.query(query_법인세_시행령)

    query_법인세_시행규칙 = """
    MATCH (시행령:Law {name: '법인세법 시행령'}), (시행규칙:Law {name: '법인세법 시행규칙'})
    MERGE (시행령)-[r:HAS_시행규칙]->(시행규칙)
    RETURN count(r) as relationships_created
    """

    법인세_시행규칙_result = graph_db.query(query_법인세_시행규칙)


    query_부가가치세_시행령 = """
    MATCH (law:Law {name: '부가가치세법'}), (시행령:Law {name: '부가가치세법 시행령'})
    MERGE (law)-[r:HAS_시행령]->(시행령)
    RETURN count(r) as relationships_created
    """

    부가가치세_시행령_result = graph_db.query(query_부가가치세_시행령)

    query_부가가치세_시행규칙 = """
    MATCH (시행령:Law {name: '부가가치세법 시행령'}), (시행규칙:Law {name:'부가가치세법 시행규칙'})
    MERGE (시행령)-[r:HAS_시행규칙]->(시행규칙)
    RETURN count(r) as relationships_created
    """

    부가가치세_시행규칙_result = graph_db.query(query_부가가치세_시행규칙)


    query_소득세_시행령 = """
    MATCH (law:Law {name: '소득세법'}), (시행령:Law {name: '소득세법 시행령'})
    MERGE (law)-[r:HAS_시행령]->(시행령)
    RETURN count(r) as relationships_created
    """

    소득세_시행령_result = graph_db.query(query_소득세_시행령)

    query_소득세_시행규칙 = """
    MATCH (시행령:Law {name: '소득세법 시행령'}), (시행규칙:Law {name: '소득세법 시행규칙'})
    MERGE (시행령)-[r:HAS_시행규칙]->(시행규칙)
    RETURN count(r) as relationships_created
    """

    소득세_시행규칙_result = graph_db.query(query_소득세_시행규칙)

    query = """
    MATCH (시행령: Law {name: '법인세법 시행령'})-[r:HAS_시행규칙]->(시행규칙: Law {name: '법인세법 시행규칙'})
    RETURN count(r)
    """

    graph_db.query(query)


    # In[25]:


    query = """
    MATCH (시행령: Law {name: '법인세법 시행령'})-[r:HAS_시행규칙]->(시행규칙: Law {name: '법인세법 시행규칙'})
    WITH r
    SKIP 1
    DELETE r
    """

    graph_db.query(query)


    query = """
    MATCH(n)
    WHERE n:항 or n:호 or n:목
    SET n:임베딩_라벨
    """
    graph_db.query(query)

    create_index_query = """
    CREATE VECTOR INDEX law_embeddings IF NOT EXISTS
    FOR (n:임베딩_라벨)
    ON (n.embedding)
    OPTIONS {
        indexConfig: {
            `vector.dimensions`: 1536,
            `vector.similarity_function`: 'cosine'}}
    """
    graph_db.query(create_index_query)

    from langchain_openai import OpenAIEmbeddings
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    query = """
    MATCH (n:임베딩_라벨)
    WHERE n.content IS NOT NULL AND n.embedding IS NULL
    RETURN n.id as id, n.content as content
    """
    law_result = graph_db.query(query)

    BATCH_SIZE = 100

    for i in range(0, len(law_result), BATCH_SIZE):
        batch = law_result[i:i+BATCH_SIZE]
        batch_texts = []
        batch_ids = []

        for line in batch:
            content_text = f"{line['id']}\n\n{line['content']}"
            if content_text.strip():
                batch_texts.append(content_text)
                batch_ids.append(line['id'])

        try:
            if batch_texts:
                batch_embeddings = embeddings.embed_documents(batch_texts)
                batch_data = [{"id": line_id, "embedding": embedding_vector} for line_id, embedding_vector in zip(batch_ids, batch_embeddings)]

                batch_update_query = """
                UNWIND $batch as item
                MATCH (n:임베딩_라벨 {id: item.id})
                CALL db.create.setNodeVectorProperty(n, 'embedding', item.embedding)
                RETURN count(n) as updated
                """

                result = graph_db.query(batch_update_query, params = {"batch": batch_data})
        except Exception as e:
            print(f"배치 임베딩 생성 실패 (배치 {i}): {str(e)}")



from langchain_openai import OpenAIEmbeddings
from langchain_neo4j import Neo4jVector
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnablePassthrough

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

vector_store = Neo4jVector.from_existing_index(
    embeddings,
    url=os.getenv("NEO4J_URI"),
    username=os.getenv("NEO4J_USERNAME"),
    password=os.getenv("NEO4J_PASSWORD"),
    database=os.getenv("NEO4J_DATABASE"),
    index_name="law_embeddings",
    node_label="임베딩_라벨",
    text_node_property="content",
    embedding_node_property="embedding",
    retrieval_query="""
    RETURN
      node.content AS text,
      score,
      {
        id: node.id,
        number: node.number,
        full_text: node.full_text
      } AS metadata
    """
)

class KG_RAG:
    def __init__(self, question, vectorstore=vector_store):
        self.question = question
        self.vectorstore = vectorstore
        self.llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)

    def vector_retrieval(self, k=5):
        docs = self.vectorstore.similarity_search(self.question, k)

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

        OPTIONAL MATCH p2 = (n)-[:CONTAINS*1..2]-(related2:임베딩_라벨)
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
        LIMIT 20
        """

        graph_results = graph_db.query(query, {"docs_id": docs_id})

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




# In[63]:


# question = "조세특례제한법상 중소기업이 결손금이 발생한 경우 결손금 소급공제 환급신청을 하여 직전 사업연도에 납부한 법인세를 환급받을 수 있다고 규정하고 있는데, 조세특례제한법상 직전 사업연도에는 중소기업에 해당되지 않았는데, 결손금이 발생한 연도에는 중소기업에 해당될 경우에도 환급이 가능한지 답변 부탁드립니다."
# result = KG_RAG(question).generate_answer()
# print(result['result'])


# In[ ]:




