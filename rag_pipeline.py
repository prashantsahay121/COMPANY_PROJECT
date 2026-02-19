from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
import re

VECTOR_PATH = "vector_store"

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma(
    persist_directory=VECTOR_PATH,
    embedding_function=embedding_model
)


def keyword_score(query, text):
    query_words = set(re.findall(r'\w+', query.lower()))
    text_words = set(re.findall(r'\w+', text.lower()))

    if not query_words:
        return 0

    overlap = query_words.intersection(text_words)
    return len(overlap) / len(query_words)



def retrieve(query: str):

    semantic_results = vectorstore.similarity_search_with_score(query, k=5)

    hybrid_results = []

    for doc, semantic_score in semantic_results:

        semantic_component = 1 / (1 + semantic_score)

        keyword_component = keyword_score(query, doc.page_content)

     
        final_score = (0.7 * semantic_component) + (0.3 * keyword_component)

        hybrid_results.append((doc, final_score))

   
    hybrid_results.sort(key=lambda x: x[1], reverse=True)

  
    return hybrid_results[:3]
