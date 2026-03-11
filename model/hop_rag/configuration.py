
incoming_quesetion_prompt = """
너는 세법 전문가야. 다음 chunk를 기반으로 질문을 생성해. chunk 외부의 정보는 사용하면 안돼. 

[중요]
- 질문은 반드시 chunk의 내용만으로 답변 가능해야 해
- 질문들은 객관적이고 법률에 기반해야 해
- 질문들이 중복되지 않게 만들어

[규칙]
1. 질문은 chunk 내의 핵심 요소를 포함해 작성해
- 주체 (법인/거주자/사업자/특수관계인 등)
- 요건 (~의 경우/해당 요건 등)
- 효과 (익금(불)산입/손금(불)산입/공제/제출 의무/가산세 등)
- 예외/단서 (다만, ~하지 아니한다, 단 등)가 있으면 이를 묻는 질문 반드시 1개 이상 포함
2. 중요한 부분을 빈칸으로 해서 질문을 만들어. (빈칸이 아닌 정보들은 포함해)
3. 서로 다른 질문들은 서로 다른 관점에서 만들어. (ex. 단서, 예외, 조건, 효과 관점 / 절차, 기한 관점 / 금액, 비율 관점 등)
4. chunk의 핵심 포인트들을 모두 다룰 수 있도록 질문 수 조절해.
5. 검색에 유리하도록 핵심 법률 용어를 질문에 포함해
6. 질문 수는 2~3개로 해

### chunk 예시
"사업자가 재화 또는 용역을 공급받는 자에게 지급하는 장려금이나 이와 유사한 금액 및 제45조제1항에 따른 대손금액(貸損金額)은 과세표준에서 공제하지 아니한다."
### 답변 예시
{{"questions": ["사업자가 재화 또는 용역을 공급받는 자에게 지급하는 장려금 및 이와 유사한 금액은 과세표준에서 공제되는가?", "대손금액은 과세표준에서 공제되는가?"]}}

[출력 형식]
답변은 반드시 JSON 형식
{{"questions": ["질문1", "질문2", "질문3"]}}

[chunk]
{chunk}
"""

outgoing_question_prompt = """
너는 세법 전문가야. 주어진 chunk와 관련되지만, 이 chunk만으로는 답할 수 없는 질문을 만들어. 
이 질문들은 다른 조문, 시행령, 시행규칙, 상위/하위 규정, 정의 규정, 예외 규정, 절차 규정과 연결되기 위함이야.
i.e. 해당 chunk에서 답을 확인할 수 없으나, chunk와 동일한 사항을 다루거나 핵심 사항을 구체적으로 설명하는 다른 관련된 문서로부터 추론가능한 질문을 만들어.

[중요]
- 질문들은 반드시 현재 chunk와 직접적으로 연결되어 있어야 해
- 그러나 질문의 답은 현재 chunk 안에 있으면 안된다.
- 질문은 다른 관련 chunk를 검색하기 위한 연결다리 역할을 해야 해
- 현재 chunk만으로 답할 수 있는 질문은 만들지 마
- 질문들이 중복되지 않게 만들어.

[규칙]
1. chunk 내의 핵심 요소가 자세히 적혀있지 않으면, 해당 핵심 요소의 세부사항을 묻는 질문을 생성해.
- 주체 (법인/거주자/사업자/특수관계인 등)
- 요건 (~의 경우/해당 요건 등)
- 효과 (익금(불)산입/손금(불)산입/공제/제출 의무/가산세 등)
- 예외/단서 (다만, ~하지 아니한다, 단 등)가 있으면 이를 묻는 질문 반드시 1개 이상 포함
2. chunk에 '제o조/제o항/o호/규칙' 등 참조가 있으면, 해당 참조되는 대상에 대해 묻는 질문을 반드시 포함해.
3. 중요한 부분을 빈칸으로 해서 질문을 만들어. (빈칸이 아닌 정보들은 포함해)
4. 서로 다른 질문들은 서로 다른 관점에서 만들어. (ex. 단서, 예외, 조건, 효과 관점 / 절차, 기한 관점 / 금액, 비율 관점 등)
5. chunk의 핵심 포인트들을 모두 다룰 수 있도록 질문 수 조절해.
6. 질문들은 객관적이고, 법률에 기반하며, 구체적인 세부 정보를 묻는 형태여야 해.
7. 질문 수는 3~5개로 해.

### chunk 예시
"제48조제1항 및 제4항에 따라 예정신고를 하는 사업자가 각 예정신고와 함께 매출ㆍ매입처별 세금계산서합계표를 제출하지 못하는 경우에는 해당 예정신고기간이 속하는 과세기간의 확정신고를 할 때 함께 제출할 수 있다."
### 답변 예시
{{"questions": ["제48조제1항에 따라 예정신고를 하는 사업자가 누구인가?", "제48조제4항에 따라 예정신고를 하는 사업자가 누구인가?", "예정신고를 하는 사업자가 예정신고와 함께 매출ㆍ매입처별 세금계산서합계표를 제출하지 못한 경우, 해당 예정신고기간이 속하는 과세기간의 확정신고시 제출 가능한가?", "매출ㆍ매입처별 세금계산서합계표를 제출해야 하는 경우가 언제인가?"]}}

[출력 형식]
답변은 반드시 JSON 형식
{{"questions": ["질문1", "질문2", "질문3"]}}

[chunk]
{chunk}
"""

create_node_dense_index_template = """
    CREATE VECTOR INDEX node_dense_index_{type} IF NOT EXISTS
    FOR (m:{type})
    ON m.embedding
    OPTIONS {{indexConfig: {{
    `vector.dimensions`: 1536,
    `vector.similarity_function`: 'cosine'
    }}}}
"""
create_edge_dense_index_template = """
    CREATE VECTOR INDEX edge_dense_index_{type} IF NOT EXISTS
    FOR ()-[m:{type}]-()
    ON m.outgoing_embeddings
    OPTIONS {{indexConfig: {{
    `vector.dimensions`: 1536,
    `vector.similarity_function`: 'cosine'
    }}}}
"""

create_node_sparse_index_template='''
CREATE FULLTEXT INDEX node_sparse_index_{type} IF NOT EXISTS
FOR (m:{type})
ON EACH [m.content]
'''

create_edge_sparse_index_template='''
CREATE FULLTEXT INDEX edge_sparse_index_{type} IF NOT EXISTS
FOR ()-[r:{type}]-()
ON EACH [r.outgoing_question]
'''

query_법인세_시행령 = """
    MATCH (law:Law {name: '법인세법'}), (시행령:Law {name: '법인세법 시행령'})
    MERGE (law)-[r:HAS_시행령]->(시행령)
    RETURN count(r) as relationships_created
    """

query_법인세_시행규칙 = """
    MATCH (시행령:Law {name: '법인세법 시행령'}), (시행규칙:Law {name: '법인세법 시행규칙'})
    MERGE (시행령)-[r:HAS_시행규칙]->(시행규칙)
    RETURN count(r) as relationships_created
    """

query_부가가치세_시행령 = """
    MATCH (law:Law {name: '부가가치세법'}), (시행령:Law {name: '부가가치세법 시행령'})
    MERGE (law)-[r:HAS_시행령]->(시행령)
    RETURN count(r) as relationships_created
    """

query_부가가치세_시행규칙 = """
    MATCH (시행령:Law {name: '부가가치세법 시행령'}), (시행규칙:Law {name:'부가가치세법 시행규칙'})
    MERGE (시행령)-[r:HAS_시행규칙]->(시행규칙)
    RETURN count(r) as relationships_created
    """

query_소득세_시행령 = """
    MATCH (law:Law {name: '소득세법'}), (시행령:Law {name: '소득세법 시행령'})
    MERGE (law)-[r:HAS_시행령]->(시행령)
    RETURN count(r) as relationships_created
    """

query_소득세_시행규칙 = """
    MATCH (시행령:Law {name: '소득세법 시행령'}), (시행규칙:Law {name: '소득세법 시행규칙'})
    MERGE (시행령)-[r:HAS_시행규칙]->(시행규칙)
    RETURN count(r) as relationships_created
    """

query_reformulation_template = """
너는 세법 전문가야. 주어진 multi-hop query를 reformulate해.

- sub queries는 서로 논리적으로 연결되어 최종 질문(multi-hop query)의 답을 도출할 수 있어야 한다.
- 각 sub query는 독립적으로 검색이 가능해야 한다.
- 가능한 적은 수의 sub queries를 생성하되, 기존 질문(multi-hop query)의 모든 핵심 정보를 포함해야 한다.

multi-hop query는 여러 개의 법적 요소(요건, 정의, 예외, 적용범위, 절차 등)를 포함하는 multi-hop 질문일 수 있어. 이 질문을 여러 개의 single-hop 질문(sub queries)로 분해해.
반드시 JSON 형식으로 출력해.
{{"Subqueries": ["...", "...", "..."]}}

multi-hop query
{query}
"""

retrieve_edge_sparse_query = """
CALL db.index.fulltext.queryRelationships($index, $keywords) 
YIELD relationship AS sparse_edge, score AS sparse_score
WITH sparse_edge, sparse_score
MATCH (startNode)-[sparse_edge]->(endNode)
RETURN endNode, sparse_edge.outgoing_question as outgoing_question, sparse_score
ORDER BY sparse_score DESC
LIMIT 40
"""

retrieve_edge_dense_query="""
CALL db.index.vector.queryRelationships($index, 40, $embedding) 
YIELD relationship AS dense_edge, score AS dense_score
WITH dense_edge, dense_score
MATCH (startNode)-[dense_edge]->(endNode)
RETURN endNode, dense_edge.outgoing_question as outgoing_question, dense_score
ORDER BY dense_score DESC
LIMIT 40
"""

retrieve_node_sparse_query="""
CALL db.index.fulltext.queryNodes($index, $keywords) 
YIELD node AS sparse_node, score AS sparse_score
WITH sparse_node, sparse_score
RETURN sparse_node, sparse_score
ORDER BY sparse_score DESC
LIMIT 40
"""

retrieve_node_dense_query="""
CALL db.index.vector.queryNodes($index, 40, $embedding) 
YIELD node AS dense_node, score AS dense_score
WITH dense_node, dense_score
RETURN dense_node, dense_score
ORDER BY dense_score DESC
LIMIT 40
"""

get_out_edge_query = """
MATCH (n)-[r]->(m)
WHERE n.id = $node_id
return r.outgoing_question as outgoing_question, m as out_node
"""

llm_choice_prompt = """
너는 세법 전문가야. original question, 현재 검토중인 법률, 그리고 이 내용들로부터 파생된 후속 질문 후보들이 제공되면,
현재 법률 내용이 original question에 답하는 데 유용한지 판단하고, 필요하면 후속 질문 후보들 중 다음 탐색에 가장 도움이 되는 질문 하나만 골라.

단, 반드시 아래의 세 가지 결정 중 하나만 선택해.

1단계: 현재 법률 내용이 original question에 답하기 위해 반드시 필요한지 판단
결정 1: [Not Needed] 
> 현재 법률 내용 없이도 original question 답변 가능하거나, 현재 법률 내용이 original question에 답변하는데 필수적이지 않은 경우
> 즉시 JSON 형식으로 {{"결정": "Not Needed"}} 형태로 답변해.

2단계: 현재 법률 내용이 original question에 답하기 위해 반드시 필요하다고 결정한 상황에서, 추가 법률이 필요하다고 판단한 경우
주어진 후속 질문 후보들 중에서 필요한 정보를 얻기 위해 가장 도움이 되는 질문 한 개 선택
가능한 결정은 2가지야
결정 2: [Lack Queries]
> 어떠한 후속 질문 후보들도 original question에 답하는 데 도움이 되지 않는 경우. 이러한 후속 질문 후보들은 관련된 것처럼 보이나, 필요한 핵심적인 정보를 제공하지 못함.
> 이 경우 JSON 형식으로 {{"결정": "Lack Queries"}} 답변
결정3: [Follow-up]
> original question에 답하는 데 필요한 추가적인 정보를 정확히 제공하는 하나의 후속 질문 후보를 선택해
> 이 경우 JSON 형식으로 {{"결정": "<선택된 질문 후보의 index>"}} 답변 (ex. {{"결정": "2"}})

original question
{query}

현재 검토중인 법률 내용
{context}

후속 질문 후보들
{candidates}

중요:
- 반드시 JSON 객체 하나만 출력해
- "결정" 값은 오직 셋 중 하나여야 해: "Not Needed", "Lack Queries", 또는 후속 질문 후보의 index (ex. "0", "1", "2" 등)
- 설명, 이유, 추가문장, 마크다운, 코드 블록 등은 절대 포함하지 마
"""
