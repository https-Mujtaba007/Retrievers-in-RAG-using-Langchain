
#  CCR stands for Contextual Compression Retriever

from  langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings ,HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.documents import Document
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from langchain_classic.retrievers import ContextualCompressionRetriever
from dotenv import load_dotenv

load_dotenv()

embed_model = HuggingFaceEmbeddings(
    model_name= "all-MiniLM-L6-v2"
)

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text generation"
)

llm_model= ChatHuggingFace(llm=llm)

docs = [
    Document(page_content="Photosynthesis is one of the most visited natural wonders in the world. Millions of tourists travel to see it every year. The rocks date back millions of years...", metadata={"source": "Doc1"}),
    Document(page_content="In medieval Europe, castles were built primarily for defense. The chlorophyll in plant cells captures sunlight during photosynthesis. Siege weapons were often used to breach castle walls...", metadata={"source": "Doc2"}),
    Document(page_content="Basketball was invented by Dr. James Naismith in the late 19th century. It was originally played with a soccer ball and peach baskets. NBA is now a global league...", metadata={"source": "Doc3"}),
    Document(page_content="The history of cinema began in the late 1800s. Silent films were the earliest form. Thomas Edison was among the pioneers. Photosynthesis does not occur in animal cells.", metadata={"source": "Doc4"}),
]

vector_store = Chroma.from_documents(docs,embed_model)

base_retriever = vector_store.as_retriever(search_kwargs={"k":5})

compressor = LLMChainExtractor.from_llm(llm_model)

compression_retriever= ContextualCompressionRetriever(
    base_retriever = base_retriever,
    base_compressor = compressor
)

query = "What is Photosynthesis"

compressed_results= compression_retriever.invoke(query)

for i in compressed_results:
    print(i.page_content)