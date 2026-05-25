
#MQR stands for Multi Query Retriever
from  langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings ,HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.documents import Document
from langchain_classic.retrievers import MultiQueryRetriever
from dotenv import load_dotenv

load_dotenv()


Embed_model = HuggingFaceEmbeddings(
    model_name= "all-MiniLM-L6-v2"
)

llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text generation"
)

llm_model= ChatHuggingFace(llm=llm)


docs = [ 
 Document(page_content="Regular exercise improves heart health and reduces risk of chronic diseases."),

 Document(page_content="A balanced diet with fruits and vegetables strengthens the immune system."),

Document(page_content="Adequate sleep is essential for mental health and brain function."),

 Document(page_content="Drinking enough water helps maintain hydration and supports digestion."),

 Document(page_content="Mental health is as important as physical health and requires regular care and attention."),

 Document(page_content="Artificial Intelligence is transforming modern software development."),

 Document(page_content="Python balnces readability with power making it popular system designs."),

Document(page_content="Climate change is one of the biggest global challenges today."),

 Document(page_content="Blockchain technology is used in cryptocurrencies and secure data systems."),

Document(page_content="Solar energy system is modern homes help balance electricity demand")
]
vector_store = Chroma.from_documents(
    documents = docs,
    embedding =Embed_model
)
simple_retriever = vector_store.as_retriever(
    search_type = 'similarity',
    search_kwargs={"k":5}
)

mqr_retriever = MultiQueryRetriever.from_llm(
    retriever = vector_store.as_retriever(search_kwargs={"k":5}),
    llm = llm_model
)

query = 'How to improve healthy energy levels and maintain balance health'

simple_result = simple_retriever.invoke(query)
mqr_result = mqr_retriever.invoke(query)

for i in simple_result:
    print(i.page_content)
 
for j in mqr_result:
    print(j.page_content)     