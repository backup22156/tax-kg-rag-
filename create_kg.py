import os
from dotenv import load_dotenv
from pathlib import Path
import certifi
import glob
import json
from langchain_neo4j import Neo4jGraph
from langchain_neo4j.graphs.graph_document import GraphDocument, Node, Relationship

from langchain_openai import OpenAIEmbeddings

def load_graph(refresh_schema=True):
    graph = Neo4jGraph(
        url=os.getenv("NEO4J_URI"),
        username=os.getenv("NEO4J_USERNAME"),
        password=os.getenv("NEO4J_PASSWORD"),
        database=os.getenv("NEO4J_DATABASE"),
        enhanced_schema=True,
        refresh_schema=refresh_schema
    )
    return graph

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

def add_rel(graph_db):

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

def build_kg():
    builder = CreatLawKG()
    builder.create_knowledgegraph()
    return builder.graph

def set_embedding_index(graph_db):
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

def create_embedding(graph_db):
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


if __name__ == "__main__":
    
    load_dotenv()
    os.environ["SSL_CERT_FILE"] = certifi.where()

    graph = load_graph(refresh_schema=False)
    reset_database(graph)

    graph_db = build_kg()

    add_rel(graph_db)
    set_embedding_index(graph_db)
    create_embedding(graph_db)
    
    print("kg 구축 완료")


    

    
    