from langchain_groq import ChatGroq
from vector_database import faiss_db
from langchain_core.prompts import ChatPromptTemplate

import os
from dotenv import load_dotenv

load_dotenv()
api_key = os.environ.get("GROQ_API_KEY")

# Step 1: Setup LLM model
llm_model = ChatGroq(model="llama-3.3-70b-versatile", api_key=api_key)

# Step 2: Document retrieval; use query + history for relevance
def retrieve_docs(query, history=None):
    retrieval_query = (history + "\n" if history else "") + query
    return faiss_db.similarity_search(retrieval_query)

# Step 3: Context construction
def get_context(documents):
    return "\n".join(doc.page_content for doc in documents)

# Step 4: Custom prompt template (includes history)
custom_prompt_template = """
Use the pieces of information provided in the context to answer the user's question.
If you don't know the answer, just say you don't know—don't make up an answer.
Don't provide anything out of the given context.

Previous Conversation:
{history}
Current Question:
{question}
Retrieved Context:
{context}
Answer:
"""

# Step 5: Main QA function—returns ONLY answer, not metadata
def answer_query(documents, model, query, history=None):
    context = get_context(documents)
    prompt = ChatPromptTemplate.from_template(custom_prompt_template)
    history_str = history if history else ""
    chain = prompt | model
    result = chain.invoke({
        "history": history_str,
        "question": query,
        "context": context
    })

    # If result is a dict with 'content', return only that
    if isinstance(result, dict) and "content" in result:
        return result["content"]
    else:
        return result
