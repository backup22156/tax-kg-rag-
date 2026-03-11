import os
import certifi
from dotenv import load_dotenv
from pathlib import Path

from langchain_openai import OpenAIEmbeddings
from langchain_neo4j import Neo4jVector
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnablePassthrough

def setup():

    try:
        base_path = Path(__file__).resolve().parent
    except NameError:
        base_path = Path().resolve()

    env_path = base_path / ".env"

    load_dotenv(env_path, override=True)
    os.environ["SSL_CERT_FILE"] = certifi.where()

def get_vectorstore():

    setup()
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    vectorstore = Neo4jVector.from_existing_index(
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

    return vectorstore
