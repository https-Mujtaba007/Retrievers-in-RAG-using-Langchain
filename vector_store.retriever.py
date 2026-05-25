from  langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

model = HuggingFaceEmbeddings(
    model_name= "all-MiniLM-L6-v2"
)

docs = [
    Document(page_content='Langchain helps developers to build LLM applications'),
    Document(page_content = ' Chroma is vector database optimised for llm based search'),
    Document(page_content='Embeddings convert text into high-dimensional vectors'),
    Document(page_content='HuggingFace provides free embedding models')
]

vector_store = Chroma.from_documents(
    documents= docs,
    embedding= model,
    collection_name= 'my_collection'
)

retriever = vector_store.as_retriever(search_kwargs={"k":2})

query = 'What is Langchain'
results = retriever.invoke(query)
for i in results:
  print(i.page_content)