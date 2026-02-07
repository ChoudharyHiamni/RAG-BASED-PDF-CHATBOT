# # ===============================
# # PDF RAG Chatbot (Local + Free)
# # ===============================

# from langchain_community.document_loaders import PyPDFLoader
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_community.embeddings import HuggingFaceEmbeddings
# from langchain_community.vectorstores import FAISS
# from langchain_community.llms import HuggingFacePipeline
# from langchain.chains.retrieval_qa.base import RetrievalQA
# from transformers import pipeline

# # -------------------------------
# # STEP 1: Load PDF
# # -------------------------------
# loader = PyPDFLoader("data/Rework.pdf")
# documents = loader.load()

# print("PDF loaded successfully")

# # -------------------------------
# # STEP 2: Split Text
# # -------------------------------
# text_splitter = RecursiveCharacterTextSplitter(
#     chunk_size=500,
#     chunk_overlap=100
# )

# docs = text_splitter.split_documents(documents)
# print(f"Total chunks created: {len(docs)}")

# # -------------------------------
# # STEP 3: Create Embeddings
# # -------------------------------
# embeddings = HuggingFaceEmbeddings(
#     model_name="sentence-transformers/all-MiniLM-L6-v2"
# )

# # -------------------------------
# # STEP 4: Store in Vector DB
# # -------------------------------
# vectorstore = FAISS.from_documents(docs, embeddings)
# print("Vector store created")

# # -------------------------------
# # STEP 5: Load Local LLM
# # -------------------------------
# hf_pipeline = pipeline(
#     "text2text-generation",
#     model="google/flan-t5-base",
#     max_length=512
# )

# llm = HuggingFacePipeline(pipeline=hf_pipeline)

# # -------------------------------
# # STEP 6: Build RAG Chain
# # -------------------------------
# qa_chain = RetrievalQA.from_chain_type(
#     llm=llm,
#     retriever=vectorstore.as_retriever(search_kwargs={"k": 2}),
#     return_source_documents=False
# )

# print("RAG chatbot is ready!\n")

# # -------------------------------
# # STEP 7: Chat Loop
# # -------------------------------
# while True:
#     query = input("Ask a question (type 'exit' to quit): ")

#     if query.lower() == "exit":
#         break

#     result = qa_chain.invoke(query)
#     print("\nAnswer:", result, "\n")

    

from langchain_community.document_loaders import PyPDFLoader
pdf_path="data/Book.pdf"
loader=PyPDFLoader(pdf_path)
documents=loader.load()

print(f"Total pages loaded: {len(documents)}")
print("Sample metadata:",documents[0].metadata)


from langchain_text_splitters import RecursiveCharacterTextSplitter
text_splitter=RecursiveCharacterTextSplitter(
    chunk_size=450,
    chunk_overlap=80
)
chunks=text_splitter.split_documents(documents)

print("Total chunks created:",len(chunks))
print("Sample chunk metadata:",chunks[0].metadata)


from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore=FAISS.from_documents(
    chunks,
    embedding_model
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 2}
)

print("Vector store created with metadata support")


from langchain_core.prompts import PromptTemplate

prompt_template = PromptTemplate(
    input_variables=["context", "question"],
    template="""
You are a helpful assistant answering questions using the book content below.

Use the context to answer the question clearly and correctly.
If an example is needed, give a simple real-life example based on the definition.
Do not repeat instructions or the context.

Context:
{context}

Question:
{question}

Answer:
"""
)

#BUILDING THA RAG CHAIN
from langchain_community.llms import HuggingFacePipeline
from transformers import pipeline
from langchain.chains import RetrievalQA

hf_pipeline=pipeline(
    "text2text-generation",
    model="google/flan-t5-base",
    max_new_tokens=200,   # ✅ FIX (not max_length)
    # temperature=0.2,
    do_sample=False,
    truncation=True
   
)

llm=HuggingFacePipeline(pipeline=hf_pipeline)
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff",
    chain_type_kwargs={
        "prompt": prompt_template,
        "verbose": False
    },
    return_source_documents=True
    # chain_type_kwargs={"prompt": prompt_template},
    # return_source_documents=True
)


while True:
    query=input("Ask a question (type 'exit) to quit):")
    if query.lower()=="exit":
        break
    
    
    response = qa_chain.invoke({"query": query})

    print("\nAnswer:\n", response["result"])

    print("\nSources:")
    seen_pages = set()
    for doc in response["source_documents"]:
        page = doc.metadata["page"]
        if page not in seen_pages:
            print(f"- Page {page} from {doc.metadata['source']}")
            seen_pages.add(page)
    # for doc in response["source_documents"]:
    #     print(f"- Page {doc.metadata['page']} from {doc.metadata['source']}")