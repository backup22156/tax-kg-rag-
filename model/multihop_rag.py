import os
import certifi
from dotenv import load_dotenv
from pathlib import Path

from langchain_neo4j import Neo4jGraph
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnablePassthrough

from law_kg.load_vectorstore import get_vectorstore

def load_graph(refresh_schema=True):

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

class Multihop_RAG:

    def __init__(self, question, vectorstore=get_vectorstore(), initial_k=5, top_k=15, max_iter=3, reranking_k=10):
        self.question = question
        self.initial_k = initial_k
        self.top_k = top_k
        self.reranking_k = reranking_k
        self.vectorstore = vectorstore
        self.graph_db = load_graph()
        self.llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
        self.max_iter = max_iter
        self.context_candidate_ids = []
        self.context_candidate = {}
        self.current_iter = 1

    def vector_retrieval(self, question):
        docs = self.vectorstore.similarity_search(question, self.initial_k)
        docs_id = []

        for doc in docs:
            docs_id.append(doc.metadata['id'])
        
        return docs_id
    
    def kg_enhance(self, docs_id):

        query = """
        MATCH (n:임베딩_라벨)
        WHERE n.id in $docs_id

        OPTIONAL MATCH p1 = (n)-[:CONTAINS*1..2]-(rel1:임베딩_라벨)
        WHERE n <> rel1

        OPTIONAL MATCH p2 = (n)-[:NEXT_TO]-(rel2:임베딩_라벨)
        WHERE n <> rel2

        OPTIONAL MATCH p3 = (n)<-[:CONTAINS*1..2]-(rel3:조문)
        WHERE n <> rel3

        WITH
            COLLECT({node:n, hop:0}) + 
            COLLECT({node:rel1, hop:length(p1)}) +
            COLLECT({node:rel2, hop:length(p2)}) +
            COLLECT({node:rel3, hop:length(p3)}) as rel
        
        UNWIND rel as r
        WITH r.node as n, min(r.hop) as min_hop
        RETURN DISTINCT n.id as id, labels(n), n.content as content, min_hop
        ORDER BY min_hop
        LIMIT $top_k 
        """

        expanded_docs = self.graph_db.query(query, {"docs_id": docs_id, "top_k": self.top_k})

        if not expanded_docs:
            return [], 1.0
        
        count = 0
        for doc in expanded_docs:
            
            if doc['id'] in self.context_candidate_ids:
                count += 1

            else:
                self.context_candidate_ids.append(doc['id'])
                self.context_candidate[doc['id']] = doc['content']

        score = count / len(expanded_docs)

        return expanded_docs, score
    
    def generate_new_query(self):

        context_pool = "\n".join(f"{id} {text}" for id, text in self.context_candidate.items())

        generate_query_prompt = """
        너는 세법 전문가야. context candidates를 바탕으로 다음 기준에 따라 orginal question에 답변하는 데 도움이 되는 새로운 질문 3개 만들어.
        * 기준 (우선순위에 따라 새로운 질문 생성)
        
        1. original question에 대해 직접적인 답이 되는 문서를 찾는 질문
        2. context candidates에 언급된 참조 조항을 찾는 질문 (ex. '법 제17조제2항의 규정에 따라 충당된 결손금'의 경우 참조 조항 제17조제2항을 검색하는 질문 생성)
        3. 예외/단서 확인을 위해 필요한 문서를 찾는 질문 (ex. '다만, 제42조제1항 각 호에 따른 평가로 인하여 발생하는 평가이익은 제외한다', '제1항은 다음 각 호의 어느 하나에 해당하는 수입배당금액에 대해서는 적용하지 아니한다.' 각각의 경우 '제42조제1항 각 호', '다음 각 호'를 확인하는 질문 생성)
        4. original question과 관련된 용어의 정의나 적용 범위를 묻는 질문
        5. context candidates 내용과 연관된 질문

        [original question]
        {question}

        [context candidates]
        {context_pool}

        [출력형식]
        검색어를 줄바꿈('\n')만으로 구분
        """
        prompt = PromptTemplate(input_variables=["question", "context_pool"], template=generate_query_prompt)
        generate_query_chain = prompt | self.llm | StrOutputParser()
        new_queries = generate_query_chain.invoke({"question": self.question, "context_pool":context_pool})
        new_queries = new_queries.split("\n")
        
        return new_queries
    
    def selection(self):

        context_pool = "\n".join(f"id: {id}, content: {text}" for id, text in self.context_candidate.items())
        
        reranking_prompt = """
        너는 세법 전문가야. original question에 대해 가장 완전하고 정확한 답변을 제공하는 상위 {reranking_k}개의 문서를 선별해.
        
        [선택 기준]
        1. 질문의 핵심 요건과 직접 관련된 본문
        2. 예외, 단서 조항(ex. 다만, 단, ~의 경우 등)
        3. 용어의 정의나 적용범위 명시된 조항

        [original_question]
        {question}

        [context candidates]
        {context_pool}

        [context_ids]
        {context_ids}

        [출력형식]
        1. JSON 형식
        2. context_ids에 존재하는 id만 선택
        [
            {{"id": "...", "content": "..."}},
            {{"id": "...", "content": "..."}},
        ]
        """

        reranking_prompt = PromptTemplate(input_variables=["reranking_k", "question", "context_pool", "context_ids"], template=reranking_prompt)
        reranked_result = (reranking_prompt | self.llm | JsonOutputParser()).invoke({"reranking_k": self.reranking_k, "question": self.question, "context_pool": context_pool, "context_ids":self.context_candidate_ids})
        reranked_id = [result['id'] for result in reranked_result]

        self.context_candidate_ids = reranked_id
        self.context_candidate = {result['id']: result['content'] for result in reranked_result}

        return reranked_result, reranked_id

    def stop_gate(self, score):
        
        context = "\n".join([content for _, content in self.context_candidate.items()])

        stop_prompt = """
        너는 세법 전문가야. context가 다음 기준들을 모두 충족시킨다면 1을 반환해
        * 기준
        1. original question에 대해 정확하고 완전하게 답변 가능함
        2. context내 언급된 모든 참조 조항을 확인함
        3. 예외/단서를 모두 확인함

        [original question]
        {question}

        [context]
        {context}

        [출력형식]
        기준 충족하면 1, 그렇지 않으면 0 반환. (오직 1 또는 0만 반환)
        """

        stop_prompt = PromptTemplate(input_variables=["question", "context"], template=stop_prompt)
        result = (stop_prompt | self.llm | StrOutputParser()).invoke({"question": self.question, "context": context})

        stop = int(result.strip()) # 0: continue 1: stop

        if stop == 1:
            return True

        if score >= 0.7:
            return True
        
        return False
    
    def generate_answer(self):

        context = "\n".join(f"id: {id}, content: {text}" for id, text in self.context_candidate.items())

        prompt = """
        너는 세법 전문가야. 아래 문맥을 근거로 질문에 답변해.
        문맥은 법률 조문 간 관계를 나타내는 지식 그래프에서 추출됐어. 이 정보를 활용해 더 정확하고 포괄적인 답변을 제공해.

        [규칙]
        1. 답변시 두괄식으로 결론 제시하고 출처(ex. 법인세법 제7조 2항)와 함께 근거를 설명해.
        2. 문맥이 질문에 대한 답변 근거를 제공하지 못하면, "제공된 자료에서 관련 내용을 찾을 수 없습니다"로 답해.
        3. 답변시 법령의 예외 조항이나 단서 조항(다만, ~의 경우 등)이 있는지 확인해서 반영해. 예외 조항(부정)이 원칙 조항(긍정)보다 우선하는지 판단해
        4. 출처는 제공된 context의 id만 사용해. 
        
        [문맥]
        {context}

        [질문]
        {question} 
        """

        prompt = PromptTemplate(template=prompt, input_variables=["context", "question"])
        chain = prompt | self.llm | StrOutputParser()
        result = chain.invoke({"context": context, "question": self.question})

        return result
    

    def chain(self):
        queries = [self.question]
        for i in range(self.max_iter):
            seed_ids = set()
            
            for query in queries:
                docs_id = self.vector_retrieval(query)
                for id in docs_id:
                    seed_ids.add(id)

            seed_ids = list(seed_ids)
            expanded_docs, score = self.kg_enhance(seed_ids)
            self.selection()
            

            if self.stop_gate(score):
                break
        
            queries = self.generate_new_query()

        return self.generate_answer()



        
