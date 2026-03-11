from law_kg.model.hop_rag.configuration import *
from law_kg.model.hop_rag.support import *

from langchain_openai import OpenAIEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser

from dotenv import load_dotenv

from langchain_neo4j.graphs.graph_document import GraphDocument, Node, Relationship

from pathlib import Path
import glob
import json
import pickle
import pandas as pd
import time
import numpy as np
from typing import Dict, Optional

class Build:

    def __init__(self, top_k_keywords=10, top_k_final=1, min_sim=0.3):
        self.llm_question_generation = ChatOpenAI(model="gpt-4o-mini", temperature=0, timeout=180, max_retries=2)
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self.graph = load_graph()
        self.node_dict = {}
        self.edges = []
        self.cache_path = Path("law_kg/model/hop_rag/cache")
        self.top_k_keywords = top_k_keywords
        self.top_k_final = top_k_final
        self.min_sim = min_sim
        self.edge_keys = []
        self.edge_cache_path = self.cache_path / "edge_dict.pkl"
    

    def query_simulation(self, input):
        questions_dict = {}

        incoming_prompt = PromptTemplate(input_variables=["chunk"], template=incoming_quesetion_prompt)
        incoming = (incoming_prompt | self.llm_question_generation | JsonOutputParser()).invoke({"chunk": input})
        incoming_questions = incoming['questions']

        outgoing_prompt = PromptTemplate(input_variables=["chunk"], template=outgoing_question_prompt)
        outgoing = (outgoing_prompt | self.llm_question_generation | JsonOutputParser()).invoke({"chunk": input})
        outgoing_questions = outgoing['questions']

        questions_dict['incoming'] = incoming_questions
        questions_dict['outgoing'] = outgoing_questions

        return questions_dict


    def generate_vertices(self):
        save_every = 100 # 노드 100개씩 중간 저장
        checkpoint_path = self.cache_path / "node_dict_raw.pkl"
        if checkpoint_path.exists():
            with open(checkpoint_path, 'rb') as f:
                node_dict = pickle.load(f)
            if node_dict is None:
                node_dict = {}
            print(f"기존 캐시 로드: {len(node_dict)}개")
        else:
            node_dict = {}

        data_path = Path("law_kg/data")
        data_files = list(data_path.glob("법인세법*.jsonl"))

        print(f"파일 수: {len(data_files)}")

        processed = 0
        start_time = time.time()

        for i, file in enumerate(data_files, 1):
            with open(file, 'r', encoding="utf-8") as f:
                lines = [json.loads(line) for line in f]
                law_name = lines[0]["law_name"]

                print(f"파일 처리 시작 {i}/{len(data_files)} : {file.name}")

                for line in lines: # chunk 단위
                    keywords = extract_keywords(line)
                        
                    조문번호 = line['조문번호']
                    조문가지번호 = line['조문가지번호']
                    조문제목 = line['조문제목']
                    label = line['level']
                    항번호 = 항_mapping(line['항번호'])
                    호번호 = 호_mapping(line['호번호'])
                    목번호 = line['목번호']
                    text = line['chunk_text']

                    law_id_list = ["law", law_name]
                    if 조문번호:
                        law_id_list.append(f"조문_{조문번호}")
                    if 조문가지번호:
                        law_id_list.append(f"가지_{조문가지번호}")
                    if 항번호:
                        law_id_list.append(f"항_{항번호}")
                    if 호번호:
                        law_id_list.append(f"호_{호번호}")
                    if 목번호:
                        law_id_list.append(f"목_{목번호}")

                    law_id = "_".join(law_id_list)
                    if law_id in node_dict:
                        continue

                    question_input = f"{line['조문제목']} {line['chunk_text']}"
                    questions_dict = self.query_simulation(question_input)

                    metadata = {'law_name': law_name, '조문번호': 조문번호, '조문가지번호': 조문가지번호, '조문제목': 조문제목, '항번호': 항번호, '호번호': 호번호, '목번호': 목번호}

                    node_dict[law_id] = {"text": text, "keywords": keywords, "label": label, "questions": questions_dict, "metadata": metadata}

                    processed += 1

                    if processed % save_every == 0:
                        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                        with open(checkpoint_path, 'wb') as f:
                            pickle.dump(node_dict, f)
                        elapsed_time = time.time() - start_time
                        print(f"저장완료: {processed}, total_cached={len(node_dict)}, elapsed={elapsed_time:.1f}")

                print(f"파일 1개 완료: {file.name}, 현재 누적 노드 수: {len(node_dict)}") 

            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            with open(checkpoint_path, 'wb') as f:
                pickle.dump(node_dict, f)
            elapsed_time = time.time() - start_time
            print(f"total: {len(node_dict)}, elapsed: {elapsed_time:.1f}")
        
        self.node_dict = node_dict

        return node_dict
    
    def embed(self, node_dict: Optional[Dict] =None, batch_size=100):

        checkpoint_path = self.cache_path / "node_dict_embedded.pkl"
        save_every_batches = 5

        if node_dict is None:
            if checkpoint_path.exists():
                with open(checkpoint_path, 'rb') as f:
                    cached = pickle.load(f)
            else:
                cached = None
            if cached is not None:
                node_dict = cached
                print(f"기존 캐시 로드: {len(node_dict)}개")
            elif self.node_dict:
                node_dict = self.node_dict
            else:
                node_dict = {}
        
        assert node_dict is not None

        items = list(node_dict.items())
        total_batches = (len(items) + batch_size - 1) // batch_size
        start_time = time.time()

        for i in range(0, len(items), batch_size):
            batch = items[i:i+batch_size]

            batch_ids = []
            batch_texts = []

            for node_id, node_data in batch:
                batch_ids.append(node_id)
                batch_texts.append(node_data['text'])

            batch_text_embeddings = self.embeddings.embed_documents(batch_texts)

            for node_id, text_emb in zip(batch_ids, batch_text_embeddings):
                node_dict[node_id]['text_embeddings'] = text_emb

            batch_incoming_flat = []
            batch_incoming_ids = []
            batch_outgoing_flat = []
            batch_outgoing_ids = []

            for node_id, node_data in batch:
                incoming_questions = node_data['questions'].get('incoming', [])
                outgoing_questions = node_data['questions'].get('outgoing', [])

                for question in incoming_questions:
                    if question.strip():
                        batch_incoming_flat.append(question)
                        batch_incoming_ids.append(node_id)

                for question in outgoing_questions:
                    if question.strip():
                        batch_outgoing_flat.append(question)
                        batch_outgoing_ids.append(node_id)

            if batch_incoming_flat:
                incoming_embeddings = self.embeddings.embed_documents(batch_incoming_flat)
                    
                incoming_emb = {node_id: [] for node_id in batch_ids}
                incoming_q = {node_id: [] for node_id in batch_ids}
                incoming_kw = {node_id: [] for node_id in batch_ids}

                    # id에 대해 q, emb 쌓기 (batch_incoming_ids에 id 중복해서 넣어놓음)
                for ids, q, emb in zip(batch_incoming_ids, batch_incoming_flat, incoming_embeddings):
                    incoming_emb[ids].append(emb)
                    incoming_q[ids].append(q)
                    incoming_kw[ids].append(extract_keywords_from_question(q))

                for ids in batch_ids:
                    node_dict[ids]['incoming_questions'] = incoming_q[ids]
                    node_dict[ids]['incoming_embeddings'] = incoming_emb[ids]
                    node_dict[ids]['incoming_keywords'] = incoming_kw[ids]

            else:
                for ids in batch_ids:
                    node_dict[ids]['incoming_questions'] = []
                    node_dict[ids]['incoming_embeddings'] = []
                    node_dict[ids]['incoming_keywords'] = []

            if batch_outgoing_flat:
                outgoing_embeddings = self.embeddings.embed_documents(batch_outgoing_flat)

                outgoing_emb = {node_id: [] for node_id in batch_ids}
                outgoing_q = {node_id: [] for node_id in batch_ids}
                outgoing_kw = {node_id: [] for node_id in batch_ids}

                for ids, q, emb in zip(batch_outgoing_ids, batch_outgoing_flat, outgoing_embeddings):
                    outgoing_emb[ids].append(emb)
                    outgoing_q[ids].append(q)
                    outgoing_kw[ids].append(extract_keywords_from_question(q))

                for ids in batch_ids:
                    node_dict[ids]['outgoing_questions'] = outgoing_q[ids]
                    node_dict[ids]['outgoing_embeddings'] = outgoing_emb[ids]
                    node_dict[ids]['outgoing_keywords'] = outgoing_kw[ids]


            else:
                for ids in batch_ids:
                    node_dict[ids]['outgoing_questions'] = []
                    node_dict[ids]['outgoing_embeddings'] = []
                    node_dict[ids]['outgoing_keywords'] = []
            
            batch_idx = i // batch_size + 1
            if batch_idx % save_every_batches == 0:
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                with open(checkpoint_path, 'wb') as f:
                    pickle.dump(node_dict, f)
                elapsed = time.time() - start_time
                print(f"중간 저장 완료 {batch_idx} / {total_batches}, elapsed time: {elapsed:.1f}, processed:{min(i+batch_size, len(items))}/{len(items)}")
            else:
                print(f"batch 완료: {batch_idx} / {total_batches}, {min(i+batch_size, len(items))}/len(items)")
        
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        with open(checkpoint_path, 'wb') as f:
            pickle.dump(node_dict, f)
        elapsed = time.time() - start_time
        print(f"전체 임베딩 완료, elapsed: {elapsed:.1f}")

        self.node_dict = node_dict
        
        return node_dict
    
    def save_nodes(self, node_dict=None):
        
        if node_dict is None:
            node_dict = self.node_dict

        with open("law_kg/model/hop_rag/cache/node_dict.pkl", 'wb') as f:
            pickle.dump(node_dict, f)
        print(f"node_dict 저장 완료")

    def node2question(self):
        with open("law_kg/model/hop_rag/cache/node_dict.pkl", 'rb') as f:
            node_data = pickle.load(f)

        node2questions = {} # 각 노드에 대한 pseudo-query 저장
        upload_nodes = {}

        for law_id, line in node_data.items():
            meta = line['metadata']
            node_properties = clean_metadata({
                "content": line['text'],
                "keywords": sorted(list(line['keywords'])),
                "embedding": line['text_embeddings'],
                "law_name": meta.get("law_name"),
                "조문번호": meta.get("조문번호"),
                "조문가지번호": meta.get("조문가지번호"),
                "조문제목": meta.get("조문제목"),
                "항번호": meta.get("항번호"),
                "호번호": meta.get("호번호"),
                "목번호": meta.get("목번호")
            })

            if law_id not in upload_nodes:

                node = Node(
                    id = law_id,
                    type = line['label'],
                    properties = node_properties
                )

                upload_nodes[law_id] = node

                questions = {"incoming_questions": line['incoming_questions'], "incoming_embeddings": line['incoming_embeddings'], "incoming_keywords": line['incoming_keywords'], 
                             "outgoing_questions": line['outgoing_questions'], "outgoing_embeddings": line['outgoing_embeddings'], "outgoing_keywords": line['outgoing_keywords']}
                node2questions[law_id] = questions
        
        self.law_dict = upload_nodes

        with open(self.cache_path / "law_dict.pkl", "wb") as f:
            pickle.dump(upload_nodes, f)
        print(f"law_dict 저장완료")

        return node2questions

    def create_edge1(self, node2questions):
        # 1) edge merging을 통해 edge 생성
        # 단, 논문처럼 모든 incoming questions와 outgoing questions 간의 키워드 및 의미적 유사도 계산하여 
        # 각 outgoing question별로 유사도가 max가 되는 incoming question 선택하기 어려우므로, (계산병목)
        # 1차적으로 키워드 유사도로 ex. 10개의 incoming questions 고르고
        # 그 다음, 의미적 유사도 함께 고려하여 1개의 incoming questions 선정하여 edge 형성

        if self.edge_cache_path.exists():
            with open(self.edge_cache_path, 'rb') as f:
                edge_dict = pickle.load(f)
            if edge_dict is None:
                edge_dict = {}
            print(f"기존 edge 캐리 로드: {len(edge_dict)}")
        else:
            edge_dict = {}

        processed = set()
        for key in edge_dict.keys():
            outgoing_id = key[0]
            processed.add(outgoing_id)

        print(f"이미 처리된 outgoing_id 수: {len(processed)}")

        count = 0
        skipped = 0

        for outgoing_id, questions in node2questions.items():
            count += 1

            if outgoing_id in processed:
                skipped += 1
                if count % 100 == 0:
                    print(f"{count}개 source 확인, skipped: {skipped}, 현재 edge 수: {len(edge_dict)}") 
                continue

            for out_q, out_emb, out_key in zip(questions['outgoing_questions'], questions['outgoing_embeddings'], questions['outgoing_keywords']):
                candidate_match = []
                out_key = transform2set(out_key)

                if not out_key:
                    continue

                for incoming_id, questions in node2questions.items():
                    if outgoing_id == incoming_id:
                        continue

                    for in_q, in_emb, in_key in zip(questions['incoming_questions'], questions['incoming_embeddings'], questions['incoming_keywords']):
                        in_key = transform2set(in_key)
                        sparse_sim = sparse_similarity(out_key, in_key)

                        if sparse_sim == 0:
                            continue

                        candidate_match.append({
                            "outgoing_id": outgoing_id,
                            "incoming_id": incoming_id,
                            "outgoing_question": out_q,
                            "incoming_question": in_q,
                            "outgoing_embedding": out_emb,
                            "incoming_embedding": in_emb,
                            "outgoing_keywords": out_key,
                            "incoming_keywords": in_key,
                            "sparse_similarity": sparse_sim,
                            "both_keywords": list(in_key & out_key)
                        })

                candidate_match.sort(key = lambda x: x['sparse_similarity'], reverse=True)
                candidate_match = candidate_match[:self.top_k_keywords]

                match = []

                for candidate in candidate_match:
                    cosine_sim = cosine_similarity(candidate['outgoing_embedding'], candidate['incoming_embedding'])
                    final_sim = 0.7 * cosine_sim + 0.3 * candidate['sparse_similarity']

                    if final_sim < self.min_sim:
                        continue
                    
                    candidate['cosine_sim'] = cosine_sim
                    candidate['final_sim'] = final_sim
                    match.append(candidate)

                match.sort(key = lambda x: x['final_sim'], reverse=True)
                match = match[:self.top_k_final]

                for m in match:
                    edge_key = (m['outgoing_id'], m['incoming_id'])

                    if edge_key not in edge_dict:
                        edge_dict[edge_key] = {
                            'source': m['outgoing_id'],
                            'target': m['incoming_id'],
                            'best_sim': m['final_sim'],
                            'outgoing_q': m['outgoing_question'],
                            'incoming_q': m['incoming_question'],
                            'outgoing_emb': m['outgoing_embedding'],
                            'incoming_emb': m['incoming_embedding'],
                            'cosine_sim':  m['cosine_sim'],
                            'sparse_sim': m['sparse_similarity'],
                            'both_keywords': set(m['both_keywords'])
                        }
                    else:
                        edge_dict[edge_key]['both_keywords'].update(m['both_keywords'])

                        if m['final_sim'] > edge_dict[edge_key]['best_sim']:
                            edge_dict[edge_key]['best_sim'] = m['final_sim']
                            edge_dict[edge_key]['outgoing_q'] = m['outgoing_question']
                            edge_dict[edge_key]['incoming_q'] = m['incoming_question']
                            edge_dict[edge_key]['outgoing_emb'] = m['outgoing_embedding']
                            edge_dict[edge_key]['incoming_emb'] = m['incoming_embedding']
                            edge_dict[edge_key]['cosine_sim'] = m['cosine_sim']
                            edge_dict[edge_key]['sparse_sim'] =  m['sparse_similarity']

            processed.add(outgoing_id)

            if count % 100 == 0:
                print(f"{count}개 source node 처리 완료, 현재 edge수: {len(edge_dict)}")
                with open(self.edge_cache_path, "wb") as f:
                    pickle.dump(edge_dict, f)
                print(f"{count}개 source 처리 완료, 현재 edge수: {len(edge_dict)}")

        self.edge_cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.edge_cache_path, 'wb') as f:
            pickle.dump(edge_dict, f)
    

        for edge in edge_dict.values():
            self.edges.append(
                Relationship(
                    source = self.law_dict[edge['source']],
                    target = self.law_dict[edge['target']],
                    type = "RELATED",
                    properties = {
                        'similarity': edge['best_sim'],
                        'outgoing_question': edge['outgoing_q'],
                        'incoming_question': edge['incoming_q'],
                        'outgoing_embeddings': edge['outgoing_emb'],
                        'incoming_embeddings': edge['incoming_emb'],
                        'cosine_similarity': edge['cosine_sim'],
                        'sparse_similarity': edge['sparse_sim'],
                        'both_keywords': list(edge['both_keywords'])
                    }
                )
            )
        
        print(f"Relationship 구성 완료: {len(self.edges)}개")

        edge1_path = self.cache_path / "edge1.pkl"
        with open(edge1_path, 'wb') as f:
            pickle.dump(self.edges, f)
        print(f"edge1 저장 완료: {len(self.edges)}")
        
        return self.edges
    
    

    def create_edge2_v2(self):
        #2) 세법 계층 구조를 반영한 edge 형성

        law_dict_path = self.cache_path / "law_dict.pkl"
        if law_dict_path.exists():
            with open(law_dict_path, 'rb') as f:
                self.law_dict = pickle.load(f)
            print(f"기존 law dict 캐리 로드: {len(self.law_dict)}")

        edge1_path = self.cache_path / "edge1.pkl"
        with open(edge1_path, 'rb') as f:
            self.edges = pickle.load(f)
        print(f"edge1 로드 완료: {len(self.edges)}")



        law_names = ['법인세법', '법인세법 시행령','법인세법 시행규칙']
        for name in law_names:
            law_id_list = ["law", name]
            law_id = "_".join(law_id_list)
            node = Node(
                id = law_id,
                type = 'Law',
                properties = {
                    'name': name,
                    'content': ""
                }
            )
            self.law_dict[law_id] = node

        def add_contains_relationship(parent, node):
            self.edges.append(
                Relationship(
                    source=parent,
                    target=node,
                    type="CONTAINS",
                    properties={}
                )
            )

        def create_parent(level: str):
            parent_id_list = ["law", law_name]

            if level == '조문내용':
                parent_id = "_".join(parent_id_list)
                return parent_id, self.law_dict[parent_id]
            
            parent_id_list.append(f"조문_{조문번호}")
            if 조문가지번호:
                parent_id_list.append(f"가지_{조문가지번호}")
            
            if level == '항':
                parent_id = "_".join(parent_id_list)
                return parent_id, self.law_dict[parent_id]
            
            if 항번호:
                parent_id_list.append(f"항_{항번호}")
            
            if level == '호':
                parent_id = "_".join(parent_id_list)
                return parent_id, self.law_dict[parent_id]
            
            if 호번호:
                parent_id_list.append(f"호_{호번호}")
            
            if level == '목':
                parent_id = "_".join(parent_id_list)
                return parent_id, self.law_dict[parent_id]
            
        siblings = {}
        for law_id, node in list(self.law_dict.items()):
            
            level = node.type
            if level not in ['조문내용', '항', '호', '목']:
                continue
            
            node_properties = node.properties
            
            law_name = node_properties.get('law_name')
            조문번호 = node_properties.get('조문번호')
            조문가지번호 = node_properties.get('조문가지번호')
            조문제목 = node_properties.get('조문제목')
            항번호 = node_properties.get('항번호')
            호번호 = node_properties.get('호번호')
            목번호 = node_properties.get('목번호')

            parent_id, parent = create_parent(level)
            add_contains_relationship(parent, node)

            key = (parent_id, level)
            if key not in siblings:
                siblings[key] = []

            siblings[key].append(node)

        for (parent_id, level), nodes in siblings.items():

            sorted_nodes = sorted(nodes, key=lambda x: sort_key(x, level))

            for prev, next in zip(sorted_nodes, sorted_nodes[1:]):
                self.edges.append(
                    Relationship(
                        source=prev,
                        target=next,
                        type="NEXT_TO",
                        properties={}
                    )
                )

        return self.edges

    def create_graph(self):

        reset_database(self.graph)
        

        nodes = list(self.law_dict.values())

        graph_doc = GraphDocument(nodes=nodes, relationships=self.edges)
        self.graph.add_graph_documents([graph_doc])

        print(f"총 노드 수: {len(self.law_dict)}")
        print(f"총 관계 수: {len(self.edges)}")

        return True

    def create_law_relation(self):
        self.graph.query(query_법인세_시행령)
        self.graph.query(query_법인세_시행규칙)

    def create_index(self):
        node_labels = ['조문내용', '항', '호', '목']
        edge_labels = ['RELATED']

        for label in node_labels:
            query = create_node_dense_index_template.format(type=label)
            self.graph.query(query)

            query = create_node_sparse_index_template.format(type=label)
            self.graph.query(query)

        for label in edge_labels:
            query = create_edge_dense_index_template.format(type=label)
            self.graph.query(query)

            query = create_edge_sparse_index_template.format(type=label)
            self.graph.query(query)

        print('인덱스 생성 완료')
        

if __name__ == "__main__":
    builder = Build()
    #node_dict = builder.generate_vertices()
    #node_dict = builder.embed(node_dict)
    #builder.save_nodes(node_dict)

    #node2question = builder.node2question()   
    #builder.create_edge1(node2question)
    builder.create_edge2_v2()
    builder.create_graph()


