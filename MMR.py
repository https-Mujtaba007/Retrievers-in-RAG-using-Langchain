
from  langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

model = HuggingFaceEmbeddings(
    model_name= "all-MiniLM-L6-v2"
)

docs = [
    Document(page_content='Langchain helps developers to build LLM applications'),
     Document(page_content='Langchain makes it easy to work with LLM'),
    Document(page_content = ' Chroma is vector database optimised for llm based search'),
    Document(page_content='Embeddings convert text into high-dimensional vectors'),
     Document(page_content='MMR helps you get diverse results when doing similarity search'),
    Document(page_content='HuggingFace provides free embedding models')
]

vector_store= Chroma.from_documents(
    documents = docs,
    embedding = model
)

retriever = vector_store.as_retriever(
    search_type = 'mmr',
    search_kwargs={"k":3 , "lambda_mult":1}

)

query = 'what is langchain'

result = retriever.invoke(query)
for i in result:
    print(i.page_content)
