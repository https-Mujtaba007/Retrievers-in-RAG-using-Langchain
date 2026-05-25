from langchain_community.retrievers import WikipediaRetriever

print("started")
retriever = WikipediaRetriever(top_k_results=2, lang='en')


query = 'Pakistan history'

docs = retriever.invoke(query)

print(len(docs))
for i in docs:
 print(i.page_content)
 
