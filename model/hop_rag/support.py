import re
from kiwipiepy import Kiwi
from typing import Any
from langchain_neo4j import Neo4jGraph
import os
import certifi
from dotenv import load_dotenv
import numpy as np
from pathlib import Path

main_words = ['과세표준','과세기간','납세의무자','납세지','과세대상','과세표준액','과세표준신고','과세표준확정신고','세액공제','세액감면','세액공제액','세액감면액','가산세','신고기한','신고불성실가산세','납부불성실가산세','무신고가산세','경정청구','수정신고','기한후신고','원천징수','원천징수의무자','원천징수세액','지급명세서',
              '내국법인','외국법인','사업연도','익금','손금','익금산입','익금불산입','손금산입','손금불산입','유보','사외유출','소득처분','배당','상여','기타사외유출','가지급금','가지급금인정이자','인정이자','업무무관자산','업무무관자산관련이자','부당행위계산부인','특수관계인','특수관계자','특수관계법인','지배주주','대주주','중소기업','중견기업','접대비','기부금','기부금한도','대손금','대손충당금','대손상각','대손요건','퇴직급여충당금','퇴직연금','감가상각','감가상각비','감가상각누계액','감가상각자산','즉시상각','준비금','연결납세','연결법인','연결모법인','연결자법인','합병','분할','현물출자','주식교환','주식이전','조직변경','청산소득','청산소득금액',
              '인정이자율','적정이자율','정상이자율','정상가격','시가','평가차익','평가손실','적격합병','적격분할','적격현물출자','적격주식교환','적격주식이전','합병대가','분할대가','자산양도차익','자산양도손실','출자지분','출자비율','지분비율','의결권','지배력','사외유출금액','유보금액','귀속시기',
              '거주자','비거주자','종합소득','종합소득금액','종합소득과세표준','종합과세','분리과세','근로소득','사업소득','이자소득','배당소득','연금소득','기타소득','양도소득','퇴직소득','필요경비','필요경비산입','필요경비불산입','총수입금액','소득금액','소득공제','인적공제','기본공제','추가공제','연금보험료공제','특별소득공제','세액공제','근로소득세액공제','근로장려금','자녀장려금',
              '부가가치세','과세사업자','면세사업자','간이과세자','일반과세자','과세표준','공급가액','공급대가','재화공급','용역공급','재화','용역','재화의수입','수입재화','영세율','면세','세금계산서','전자세금계산서','수정세금계산서','매출세액','매입세액','매입세액공제','매입세액불공제','의제매입세액','간이과세','간이과세배제','과세기간','예정신고','확정신고','환급세액','조기환급',
              '공급시기','세금계산서발급','세금계산서교부','전자세금계산서발급','수정세금계산서발급','대손세액공제',
              ]


stop_words = [
    "경우", "때", "것", "수", "등", "및", "또는", "다만", "따라", "하여", "대한", "관련", "대하여", "따른", "의한", "의하여",
    "규정", "기준", "대상", "해당", "포함", "제외", "말한다", "아니한다", "한다", "정한다", "정하는", "정한", 
    "제", "조", "항", "호", "목", "각", "그", "이", "본", "동", "내", "외", "가", "등",
    "있는", "없는", "한다", "된다", "하여야", "할", "수", "있다", "없다", "한다면", 
]

patterns = [
    r"제\s*\d+\s*조(?:의\s*\d+)?\s*제\s*\d+\s*항\s*제\s*\d+\s*호",
    r"제\s*\d+\s*조(?:의\s*\d+)?\s*제\s*\d+\s*항",
    r"제\s*\d+\s*조(?:의\s*\d+)?",
    r"제\s*\d+\s*항",
    r"제\s*\d+\s*호",  
]

kiwi = Kiwi()

for term in main_words:
    kiwi.add_user_word(term, "NNP", 10)

def remove_blank(text):
    text = text.strip()
    text = re.sub(r"\s+", "", text)
    return text


def extract_keywords(chunk) -> set:
    keywords = set()

    keywords.add(remove_blank(chunk['조문제목']))

    text = f"{str(chunk['조문제목']).strip()} {str(chunk['chunk_text']).strip()}"

    for pattern in patterns:
        match = re.findall(pattern, text)
        for m in match:
            keywords.add(remove_blank(m))

    tokens = kiwi.tokenize(text)
    for token in tokens:
        token: Any
        form = remove_blank(token.form)
        tag = token.tag

        if tag in {"NNP", "NNG"}:
            if len(form) >= 2 and form not in stop_words:
                keywords.add(form)

    return keywords

def extract_keywords_from_question(question: str):
    text = remove_blank(question)
    if not text:
        return set()

    keywords = set()

    for pattern in patterns:
        match = re.findall(pattern, text)
        for m in match:
            keywords.add(remove_blank(m))

    tokens = kiwi.tokenize(text)
    for token in tokens:
        token: Any
        form = remove_blank(token.form)
        tag = token.tag

        if tag in {"NNP", "NNG"}:
            if len(form) >= 2 and form not in stop_words:
                keywords.add(form)
                
    keywords.add(text)

    return keywords
    
def 항_mapping(num):
        mapping = {
            "①": 1, "②": 2, "③": 3, "④": 4, "⑤": 5,
            "⑥": 6, "⑦": 7, "⑧": 8, "⑨": 9, "⑩": 10,
            "⑪": 11, "⑫": 12, "⑬": 13, "⑭": 14, "⑮": 15,
        }
        int_num = mapping.get(num)
        return int_num

def 호_mapping(num):
    mapping = {
        "1.": 1, "2.": 2, "3.": 3, "4.": 4, "5.": 5,
        "6.": 6, "7.": 7, "8.": 8, "9.": 9, "10.": 10,
        "11.": 11, "12.": 12, "13.": 13, "14.": 14, "15.": 15
    }
    int_num = mapping.get(num)
    return int_num

def load_graph(refresh_schema=False):

    try:
        base_path = Path(__file__).resolve().parent
    except NameError:
        base_path = Path().resolve()

    env_path = base_path / ".env"

    load_dotenv(env_path, override=True)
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

def transform_keywords(s: set):
    if s is None or isinstance(s, float):
        return tuple()
    return tuple(sorted(s))

def sparse_similarity(a,b):
    # 키워드 유사도
    if not a and not b:
        return 0.0
    union = a | b
    if not union:
        return 0.0
    intersection = a & b
    return float(len(intersection) / len(union))

def sparse_similarities_df(df):
    keywords = df['keywords'].apply(transform_keywords).unique()
    sparse_similarities = {}

    sparse_similarities[((), ())] = 0

    for i in range(len(keywords)):
        for j in range(i, len(keywords)):
            set_i = set(keywords[i])
            set_j = set(keywords[j])

            sim = sparse_similarity(set_i, set_j)
            sparse_similarities[(keywords[i], keywords[j])] = sim
            sparse_similarities[(keywords[j], keywords[i])] = sim

    return sparse_similarities

def semantic_similarity(incoming_df, outgoing_df):
    incoming = np.array(incoming_df['embedding'].tolist())
    outgoing = np.array(outgoing_df['embedding'].tolist())
    
    dense_similarity = outgoing.dot(incoming.T)
    outcome = dense_similarity.flatten().tolist()
    
    return outcome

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

def cosine_similarity(a, b):
    a = np.array(a, dtype=np.float32)
    b = np.array(b, dtype=np.float32)

    a1 = np.linalg.norm(a)
    b1 = np.linalg.norm(b)

    if a1 == 0 or b1 == 0:
        return 0
    
    return float(np.dot(a, b) / (a1 * b1))

def transform2set(keywords):
    if keywords is None:
        return set()
    if isinstance(keywords, set):
        return {k for k in keywords if k}
    if isinstance(keywords, list):
        return {k for k in keywords if k}
    return set()

def normalize_num(value):
    if value is None:
        return None
    s = str(value).strip().replace(".", "")
    
    digits = "".join(ch for ch in s if ch.isdigit())
    if digits:
        return int(digits)
    return s

def sort_key(node, level):
    meta = node.properties.get("metadata", {})

    if level == '조문내용':
        return (normalize_num(meta.get('조문번호')) or 10**5, normalize_num(meta.get('조문가지번호')) or 0)

    if level == '항':
        return normalize_num(meta.get('항번호')) or 10**9
    if level == '호':
        return normalize_num(meta.get('호번호')) or 10**9
    if level == '목':
        x = normalize_num(meta.get('목번호'))
        return x if x is not None else "힣"
    
    return 10**9

def clean_metadata(meta):
    return {k:v for k, v in meta.items() if v is not None}

def softmax(score: dict):

    max_score = max(score.values())
    exp_score = {k: np.exp(v - max_score) for k, v in score.items()}
    summation = sum(exp_score.values())

    return{k: v / summation for k, v in exp_score.items()}

def normalize_text(x, max_chars=None):
    import re

    if x is None:
        x = ""
    else:
        x = str(x)

    x = x.replace("\x00", " ")
    x = re.sub(r"<[^>]+>", " ", x)
    x = re.sub(r"\s+", " ", x).strip()

    if max_chars is not None:
        x = x[:max_chars]

    return x


"""
    def create_edge2(self):
        #2) 세법 계층 구조를 반영한 edge 형성

        edge1_path = self.cache_path / "edge1.pkl"
        with open(edge1_path, 'rb') as f:
            self.edges = pickle.load(f)
        print(f"edge1 로드 완료: {len(self.edges)}")

        relationships = [] # 각 항목은 (출발, 출발의 label, 도착, 도착의 label, 관계타입)
        current_항 = []
        current_호 = []
        current_목 = []
        
        for law_id, node in list(self.law_dict.items()):

            metadata = node.properties['metadata']
            level = node.type
            
            law_name = metadata.get('law_name')
            조문번호 = metadata.get('조문번호')
            조문가지번호 = metadata.get('조문가지번호')
            조문제목 = metadata.get('조문제목')
            항번호 = metadata.get('항번호')
            호번호 = metadata.get('호번호')
            목번호 = metadata.get('목번호')
            
            if level == '조문':
                parent_id_list = ["law", law_name]
                parent_id = "_".join(parent_id_list)
                relationships.append({'source': parent_id, 'target': law_id, 'type': 'CONTAINS'})
                current_항 = []
                current_호 = []
                current_목 = []
            
            if level == '항':
                parent_id_list = ["law", law_name]
                if 조문번호:
                    parent_id_list.append(f"조문_{조문번호}")
                if 조문가지번호:
                    parent_id_list.append(f"가지_{조문가지번호}")
                parent_id = "_".join(parent_id_list)

                relationships.append({'source': parent_id, 'target': law_id, 'type': 'CONTAINS'})

                if current_항:
                    relationships.append({'source': current_항[-1], 'target': law_id, 'type': 'NEXT_TO'})
                
                current_항.append(law_id)
                current_호 = []
                current_목 = []

            if level == '호':
                if 항번호 is None:
                    항_id_list = ["law", law_name, f"조문_{조문번호}"]
                    if 조문가지번호:
                        항_id_list.append(f"가지_{조문가지번호}")
                    항_id_list.append(f"항_기본")
                    항_id = "_".join(항_id_list)

                    if 항_id not in self.law_dict:
                        항_node = Node(
                            id = 항_id,
                            type = '항',
                            properties = {
                                "content": "",
                                "keywords": [],
                                "metadata": {
                                    "law_name": law_name,
                                    "조문번호": 조문번호,
                                    "조문가지번호": 조문가지번호,
                                    "조문제목": 조문제목,
                                    "항번호": "기본",
                                    "호번호": None,
                                    "목번호": None,
                                    "임시노드": True
                                }
                            }
                        )
                    
                        self.law_dict[항_id] = 항_node
                    parent_id = 항_id

                else:
                    parent_id_list = ["law", law_name, f"조문_{조문번호}"]
                    if 조문가지번호:
                        parent_id_list.append(f"가지_{조문가지번호}")
                    parent_id_list.append(f"항_{항번호}")
                    parent_id = "_".join(parent_id_list)

                relationships.append({'source': parent_id, 'target': law_id, 'type': 'CONTAINS'})

                if current_호:
                    relationships.append({'source': current_호[-1], 'target': law_id, 'type': 'NEXT_TO'})

                current_호.append(law_id)
                current_목 = []
            
            if level == '목':
                if 항번호 is None:
                    항_id_list = ["law", law_name, f"조문_{조문번호}"]
                    if 조문가지번호:
                        항_id_list.append(f"가지_{조문가지번호}")
                    항_id_list.append(f"항_기본")
                    항_id = "_".join(항_id_list)
                    항번호 = '기본'

                    if 항_id not in self.law_dict:
                        항_node = Node(
                            id = 항_id,
                            type = '항',
                            properties = {
                                "content": "",
                                "keywords": [],
                                "metadata": {
                                    "law_name": law_name,
                                    "조문번호": 조문번호,
                                    "조문가지번호": 조문가지번호,
                                    "조문제목": 조문제목,
                                    "항번호": 항번호,
                                    "호번호": None,
                                    "목번호": None,
                                    "임시노드": True
                                }
                            }
                        )
                    
                        self.law_dict[항_id] = 항_node
                
                if 호번호 is None:
                    호_id = f"{항_id}_호_기본"
                    호번호 = '기본'

                    if 호_id not in self.law_dict:
                        호_node = Node(
                            id = 호_id,
                            type = '호',
                            properties = {
                            "content": "",
                            "keywords": [],
                            "metadata": {
                                "law_name": law_name,
                                "조문번호": 조문번호,
                                "조문가지번호": 조문가지번호,
                                "조문제목": 조문제목,
                                "항번호": 항번호,
                                "호번호": 호번호,
                                "목번호": None,
                                "임시노드": True
                            }
                        }
                        )
                        self.law_dict[호_id] = 호_node

                parent_id_list = ["law", law_name, f"조문_{조문번호}"]
                if 조문가지번호:
                    parent_id_list.append(f"가지_{조문가지번호}")
                parent_id_list.append(f"항_{항번호}")
                parent_id_list.append(f"호_{호번호}")
                parent_id = "_".join(parent_id_list)

                relationships.append({'source': parent_id, 'target': law_id, 'type': 'CONTAINS'})

                
                if current_목:
                    relationships.append({'source': current_목[-1], 'target': law_id, 'type': 'NEXT_TO'})
                current_목.append(law_id)

        for rel in relationships:
            self.edges.append(
                Relationship(
                    source = self.law_dict[rel['source']],
                    target = self.law_dict[rel['target']],
                    type = rel['type'],
                    properties = {}
                )
            )

        return self.edges
"""
