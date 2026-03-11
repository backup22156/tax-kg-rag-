from law_kg.model.hop_rag.configuration import *
from law_kg.model.hop_rag.support import *

import numpy as np
from neo4j import GraphDatabase

from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

from collections import deque
from collections import defaultdict
import re

class Retriever:
    def __init__(self, query, max_hop=3, initial_k=40, final_k=20, top_k=10, mode='node'):
        self.query = query
        self.llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self.graph = load_graph()
        self.max_hop = max_hop
        self.initial_k = initial_k # for retrieval 단계
        self.final_k = final_k # for retrieval 단계
        self.Cqueue_ids = set()
        self.Ccount = defaultdict(int) 
        self.top_k = top_k # for pruning 단계
        self.mode = mode # str: hybrid or node "retrieval 단계"


    def process_query(self, query):
        query_embedding = self.embeddings.embed_query(query)
        query_keywords = list( extract_keywords_from_question(query))
        sparse_query = " OR ".join([f'"{keyword}"' for keyword in query_keywords if keyword])

        return query_embedding, query_keywords, sparse_query

    def query_reformulation(self):
        prompt = PromptTemplate(input_variables=["query"], template=query_reformulation_template)
        reformulated = (prompt | self.llm | JsonOutputParser()).invoke({"query": self.query})

        return reformulated
    
    def hybrid_retrieve_edge(self, keywords, embedding):
        mapping = {}

        sparse_result = self.graph.query(retrieve_edge_sparse_query, params={"index": "edge_sparse_index_RELATED", "keywords": keywords}) or []
        for record in sparse_result:
            end_node = record['endNode']
            score = record['sparse_score']
            question = record['outgoing_question']
            
            node_id = end_node['id']
            
            if node_id not in mapping:
                mapping[node_id] = {
                    "node": end_node,
                    "sparse_score": score,
                    "dense_score": 0,
                    "questions": set([question]) if question else set()
                }
            else:
                mapping[node_id]['sparse_score'] = max(mapping[node_id]['sparse_score'], score)
                mapping[node_id]['questions'].add(question)

        dense_result = self.graph.query(retrieve_edge_dense_query, params={"index": "edge_dense_index_RELATED", "embedding": embedding}) or []
        for record in dense_result:
            end_node = record['endNode']
            score = record['dense_score']
            question = record['outgoing_question']

            node_id = end_node['id']

            if node_id not in mapping:
                mapping[node_id] = {
                    "node": end_node,
                    "sparse_score": 0,
                    "dense_score": score,
                    "questions": set([question])
                }
            else:
                mapping[node_id]['dense_score'] = max(mapping[node_id]['dense_score'], score)
                mapping[node_id]['questions'].add(question)

        results = []
        for node_id, data in mapping.items():
            score = data['sparse_score'] + data['dense_score']
            results.append((data['node'], score, sorted(data['questions'])))

        results.sort(key=lambda x: x[1], reverse=True)
        
        return results

    def hybrid_retrieve_node(self, keywords, embedding):
        sparse_indexes = ["node_sparse_index_조문내용", "node_sparse_index_항", "node_sparse_index_호", "node_sparse_index_목"]
        dense_indexes = ["node_dense_index_조문내용", "node_dense_index_항", "node_dense_index_호", "node_dense_index_목"]
        
        mapping = {}

        for index in sparse_indexes:
            sparse_result = self.graph.query(retrieve_node_sparse_query, params={"index": index, "keywords": keywords}) or []

            for record in sparse_result:
                node = record['sparse_node']
                score = record['sparse_score']
                node_id = node['id']

                if node_id not in mapping:
                    mapping[node_id] = {"node": node, "sparse_score": score, "dense_score": 0}

                else:
                    mapping[node_id]['sparse_score'] = max(mapping[node_id]['sparse_score'], score)
        
        for index in dense_indexes:
            dense_result = self.graph.query(retrieve_node_dense_query, params={"index": index, "embedding": embedding}) or []
            
            for record in dense_result:
                node = record['dense_node']
                score = record['dense_score']
                node_id = node['id']

                if node_id not in mapping:
                    mapping[node_id] = {"node": node, "sparse_score": 0, "dense_score": score}
                else:
                    mapping[node_id]['dense_score'] = max(mapping[node_id]['dense_score'], score)
            
        results = []
        for node_id, data in mapping.items():
            score = data['sparse_score'] + data['dense_score']
            results.append((data['node'], score))

        results.sort(key=lambda x: x[1], reverse=True)

        return results

    def retrieval_phase(self):
        # 논문상 코드는 edge 검색 먼저하고, edge 결과가 없거나 결과 score가 낮으면 node 검색하는 방식
        # 수정: edge 검색 후 최대 topk/2개 확보, topk 나머지를 node 검색으로 채움
        # 또한 논문상 코드는 이 결과로 1등 한 개만 뽑지만, 논문 본문에서는 query 당 topk의 출발점을 선정하므로 이 함수가 topk개의 vj를 리턴하도록 함

        total_entry_nodes = []
        merged = {}
        subqueries = [self.query] + self.query_reformulation()['Subqueries']
        for subquery in subqueries:
            query_embedding, query_keywords, sparse_query = self.process_query(subquery)

            entry_nodes = []
            seen_ids = set()

            if self.mode == 'hybrid':

                edge_result = self.hybrid_retrieve_edge(sparse_query, query_embedding)
                for node, score, questions in edge_result:
                    node_id = node['id']
                    if node_id not in seen_ids:
                        entry_nodes.append((node, score))
                        seen_ids.add(node_id)
                    if len(entry_nodes) >= self.initial_k // 2:
                        break

            node_result = self.hybrid_retrieve_node(sparse_query, query_embedding)
            for node, score in node_result:
                node_id = node['id']
                if node_id not in seen_ids:
                    entry_nodes.append((node, score))
                    seen_ids.add(node_id)
                if len(entry_nodes) >= self.initial_k:
                    break
        
        
            for node, score in entry_nodes:
                node_id = node['id']
                if node_id not in merged:
                    merged[node_id] = {"node": node, "score": score, "freq": 1, "subqueries": [subquery]}
                else:
                    merged[node_id]['score'] = max(merged[node_id]['score'], score)
                    merged[node_id]['freq'] += 1
                    merged[node_id]['subqueries'].append(subquery)

        for node_id, data in merged.items():
            score = data['score'] + 0.05 * data['freq']
            total_entry_nodes.append((data['node'], score, data['freq'], data['subqueries']))

        total_entry_nodes.sort(key=lambda x: x[1], reverse=True)

        return total_entry_nodes[:self.final_k]


    def get_llm_choice(self, current_node):
        out_questions = []
        out_nodes = []

        result = self.graph.query(get_out_edge_query, params={"node_id": current_node['id']}) or []
        for record in result:
            outgoing_question = record['outgoing_question']
            out_node = record['out_node']
            if out_node['id'] not in self.Cqueue_ids:
                out_questions.append(outgoing_question)
                out_nodes.append(out_node)
            else:
                self.Ccount[out_node['id']] += 1  
        
        if not out_questions:
            return "Lack Queries"

        questions = {i: q for i, q in enumerate(out_questions, 1)}
        que2node = {q: n for q, n in zip(out_questions, out_nodes)}

        template = PromptTemplate(input_variables=["query", "context", "candidates"], template = llm_choice_prompt)
        outcome = (template | self.llm | JsonOutputParser()).invoke({"query": self.query, "context":current_node['content'], "candidates": questions})
        decision = str(outcome.get("결정", "").strip())

        if decision == "Lack Queries":
            return 'Lack Queries'
        if decision == "Not Needed":
            return 'Not Needed'
                
        if decision.isdigit():
            choice = int(decision)
            if choice in questions:
                selected_question = questions[choice]
                return "Follow-up", que2node[selected_question] # node 반환

    
        match = re.match(r"\d+", decision)
        choice = int(match.group() if match else "")
        if choice in questions:
            selected_question = questions[choice]
            return "Follow-up", que2node[selected_question] # node 반환
        
        if decision in que2node:
            return 'Follow-up', que2node[decision]

        for q, node in que2node.items():
            if decision and decision in q:
                return 'Follow-up', node
            if decision and q in decision:
                return 'Follow-up', node

        print(f"fail extraction")
        return 'Lack Queries'

    def reasoning_phase(self, entry_nodes): # entry_ndoes: list of (node, score, freq, subqueries)

        selected_nodes = {}
        
        queue = deque()
        for node, score, freq, subqueries in entry_nodes:
            queue.append((node, score, 0))
            self.Cqueue_ids.add(node['id'])
            self.Ccount[node['id']] += 1

            if node['id'] not in selected_nodes:
                selected_nodes[node['id']] = {
                    "node": node,
                    "score": score,
                    "count": 1,
                    "hop": 0
                }
            else:
                selected_nodes[node['id']]['count'] += 1
                selected_nodes[node['id']]['score'] = max(selected_nodes[node['id']]['score'], score)
        
        while queue:
            current_node, current_score, hop = queue.popleft()

            if hop >= self.max_hop:
                continue

            decision = self.get_llm_choice(current_node)
            if decision == 'Lack Queries' or decision == 'Not Needed':
                continue
            
            _, next_node = decision
            next_node_id = next_node['id']
            
            self.Ccount[next_node_id] += 1
            if next_node_id not in selected_nodes:
                selected_nodes[next_node_id] = {
                    "node": next_node,
                    "score": current_score, 
                    "count": self.Ccount[next_node_id],
                    "hop": hop + 1
                }

            else:
                selected_nodes[next_node_id]['score'] = max(selected_nodes[next_node_id]['score'], current_score)
                selected_nodes[next_node_id]['count'] = self.Ccount[next_node_id]
                selected_nodes[next_node_id]['hop'] = min(selected_nodes[next_node_id]['hop'], hop+1)

            if next_node_id not in self.Cqueue_ids:
                self.Cqueue_ids.add(next_node_id)
                queue.append((next_node, current_score, hop + 1))

        return selected_nodes        

    def pruning_phase(self, selected_nodes):
        
        query_embedding, query_keywords, sparse_query = self.process_query(self.query)
        helpfulness = {}

        dense_dict = {}
        sparse_dict = {}
        for node_id, data in selected_nodes.items():
            node = data['node']
            keywords = node['keywords']
            embedding = node['embedding']

            dense_sim = cosine_similarity(embedding, query_embedding)
            sparse_sim = sparse_similarity(transform2set(query_keywords), transform2set(keywords))

            dense_dict[node_id] = dense_sim
            sparse_dict[node_id] = sparse_sim

        dense_norm = softmax(dense_dict)
        sparse_norm = softmax(sparse_dict)
        # dense_sim과 sparse_sim의 scale이 다를까봐 softmax 함수로 정규화 후 sim score 계산

        total_visit = sum(self.Ccount.values()) + 1e-5

        for node_id, data in selected_nodes.items():
            sim_score = (dense_norm[node_id] + sparse_norm[node_id]) * 0.5 
            imp_score = data['count'] / total_visit
            helpfulness[node_id] = 0.8 * sim_score + 0.2 * imp_score
        
        outcome = sorted(helpfulness.items(), key=lambda x: x[1], reverse=True)
        final_context = []
        final_score = {}
        for i in range(min(self.top_k, len(outcome))):
            node_id = outcome[i][0]
            node = selected_nodes[node_id]['node']
            final_context.append(node) # node
            final_score[node_id] = outcome[i][1] # helpfulness
        
        return final_context, final_score

    def kg_expansion(self, final_context):
        query = """
        MATCH (n)
        WHERE n.id IN $node_id
        
        OPTIONAL MATCH p = (parent)-[:CONTAINS*1..2]->(n)
        WHERE parent <> n

        WITH n, parent, length(p) as depth

        UNWIND [n, parent] as node
        with DISTINCT node, depth
        WHERE node.content is not null

        RETURN node, node.id as id, labels(node) as labels, node.content as content, depth

        ORDER BY depth
        LIMIT 3
        """

        existing_ids = {node['id'] for node in final_context}
        expanded = list(final_context)

        for node in final_context:
            expansion = self.graph.query(query, params={'node_id': [node['id']]})
            for item in expansion:
                if item['id'] not in existing_ids:
                    expanded.append(item['node'])
                    existing_ids.add(item['id'])

        context = "\n\n".join([f"{c['id']} {c['content']}" for c in expanded])

        return context

    def pipeline(self):

        entry_nodes = self.retrieval_phase()
        selected_nodes = self.reasoning_phase(entry_nodes)
        final_context, final_score = self.pruning_phase(selected_nodes)
        context = self.kg_expansion(final_context)

        return context









        


