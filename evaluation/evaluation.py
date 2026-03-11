from multiprocessing import context
import os
import glob
import json
import logging
import pandas as pd
from datasets import Dataset
from pathlib import Path
from law_kg.model.hop_rag.support import normalize_text
from datetime import datetime

from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_recall, context_precision
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.run_config import RunConfig

from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings

base_path = Path(__file__).resolve().parent
data_path = base_path / "data"
output_path = base_path / "output"
output_path.mkdir(parents=True, exist_ok=True)

metric = ['faithfulness', 'answer_relevancy', 'context_recall', 'context_precision']
cols = ['faithfulness', 'answer_relevancy', 'context_recall', 'context_precision', 'generation', 'retrieval', 'overall']

def get_dataset(test_data, version:str):
    answers = []
    contexts = []
    questions = []
    ground_truths = []

    for item in test_data:
        query = item['query']

        if version == 'basic':
            from law_kg.model.basic_kgrag import KG_RAG
            pipeline = KG_RAG(query)
            docs_id = pipeline.vector_retrieval()
            context, graph_results = pipeline.expand_context(docs_id)
            answer = pipeline.generate_answer(context, graph_results)['result']

        elif version == 'multihop':
            from law_kg.model.multihop_rag import Multihop_RAG
            pipeline = Multihop_RAG(query)
            answer = pipeline.chain()
            context = "\n".join(f"id: {id}, content: {text}" for id, text in pipeline.context_candidate.items())
                    
        elif version == 'hop_rag':
            from law_kg.model.hop_rag.hop_rag_generator import Generator as Hop_RAG
            from law_kg.model.hop_rag.hop_rag_retriever import Retriever
            pipeline = Hop_RAG(query)
            answer = pipeline.generate_answer()
            context = Retriever(query).pipeline()
            
        answers.append(normalize_text(answer))
        contexts.append([normalize_text(context)])
        questions.append(normalize_text(query))
        ground_truths.append(normalize_text(item['answer']))

        

    dataset = Dataset.from_dict(
        {
            "user_input": questions,
            "response": answers,
            "retrieved_contexts": contexts,
            "reference": ground_truths
        }
    )

    return dataset

def calculate(dataframe):

    dataframe = dataframe.copy()

    for m in metric:
        dataframe[m] = pd.to_numeric(dataframe[m], errors='coerce').fillna(0)

    dataframe['generation'] = (dataframe['faithfulness'] + dataframe['answer_relevancy']) / 2
    dataframe['retrieval'] = (dataframe['context_recall'] + dataframe['context_precision']) / 2
    dataframe['overall'] = dataframe[metric].mean(axis=1, numeric_only=True)

    return dataframe


def eval(version:str, n_tries=3):
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    llm = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0,
        max_tokens=4000,
        openai_api_key=os.getenv('OPENAI_API_KEY')
    )

    llm_ragas = LangchainLLMWrapper(llm)
    embedding_ragas = LangchainEmbeddingsWrapper(embeddings)
    run_config = RunConfig(max_retries=3, timeout=180)

    file_paths = sorted(data_path.glob("test_*.json"))
    if version == 'hop_rag':
        file_paths = sorted(data_path.glob("test_법인세법.json"))

    law_mean_rows = []
    law_best_rows = []
    # all_best_details = []

    for path in file_paths:
        law_name = path.stem.replace("test_", "")
        print(f"{law_name} 평가 중")

        with open(path, 'r', encoding="utf-8") as f:
            test_data = json.load(f)

            try_details = []
            
            for i in range(n_tries):
                print(f"{law_name}: {i+1}번째 evalution")

                dataset = get_dataset(test_data, version)

                result = evaluate(
                    dataset=dataset,
                    metrics=[faithfulness, answer_relevancy, context_recall, context_precision],
                    llm=llm_ragas,
                    embeddings=embedding_ragas,
                    batch_size=1,
                    run_config=run_config,
                    raise_exceptions=False
                )

                df_try = result.to_pandas()
                df_try['try_no'] = i + 1
                df_try['law_name'] = law_name
                df_try['version'] = version

                df_try = calculate(df_try)
                try_details.append(df_try)

            all_tries_df = pd.concat(try_details, ignore_index=True) # 전체 try 결과

            try_scores = (all_tries_df.groupby("try_no")[metric].mean().mean(axis=1, numeric_only=True))

            best_try_no = int(try_scores.idxmax())
            best_try_df = all_tries_df[all_tries_df['try_no'] == best_try_no].copy()

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            best_detail_path = output_path / f"{law_name}_{version}_best_try_{timestamp}.csv"
            best_try_df.to_csv(best_detail_path, index=False, encoding="utf-8-sig")

            mean_tries = all_tries_df.mean(axis=0, numeric_only=True)
            row = {"law_name": law_name, "version": version}
            for c in cols:
                row[c] = float(mean_tries[c])
            law_mean_rows.append(row)

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            mean_tries_path = output_path / f"{law_name}_{version}_mean_tries_{timestamp}.csv"
            pd.DataFrame([law_mean_rows[-1]]).to_csv(mean_tries_path, index=False, encoding="utf-8-sig")
            
            best_try_mean = best_try_df[cols].mean(axis=0, numeric_only=True)
            row = {"law_name": law_name, "version": version, "best_try_no": best_try_no}
            for c in cols:
                row[c] = float(best_try_mean[c])
            law_best_rows.append(row)
    
    mean_df = pd.DataFrame(law_mean_rows)
    overall_mean = mean_df[cols].mean(axis=0, numeric_only=True)
    overall_row = []
    row = {"law_name": '전체 평균', "version": version}
    for c in cols:
        row[c] = float(overall_mean[c])
    overall_row.append(row)
    
    mean_summary = pd.concat([mean_df, pd.DataFrame([overall_row])], ignore_index=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    mean_summary_path = output_path / f"mean_summary_{version}_{timestamp}.csv"
    mean_summary.to_csv(mean_summary_path, index=False, encoding="utf-8")

    print(f"{version} 저장 완료")


if __name__ == "__main__":
    logging.getLogger("ragas").setLevel(logging.ERROR)
    logging.getLogger("openai").setLevel(logging.ERROR)

    try:
        #eval(version='basic')
        #eval(version='multihop')
        eval(version='hop_rag')
    except Exception as e:
        print(f"eval 실패: {type(e).__name__}: {e}")

    print("평가 완료")

    
