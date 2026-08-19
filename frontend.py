import streamlit as st
from rag_pipeline import answer_query, retrieve_docs, llm_model

# Initialize chat history for multi-turn chat
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

# Upload PDF as before
uploaded_file = st.file_uploader(
    "Upload PDF",
    type="pdf",
    accept_multiple_files=False
)

# Display previous conversation as a chat transcript
st.write("### AI Lawyer Chat")
for exchange in st.session_state["chat_history"]:
    st.chat_message(exchange["role"]).write(exchange["content"])

# Show chat input BELOW previous messages, only AFTER PDF is uploaded
if uploaded_file:
    user_query = st.chat_input("Type your question or follow-up…")
    if user_query:  # Runs if user submits a new question or follow-up
        st.chat_message("user").write(user_query)

        # Create context from previous chat (last 5 exchanges)
        history = ""
        for exchange in st.session_state["chat_history"][-5:]:
            history += f"{exchange['role'].capitalize()}: {exchange['content']}\n"

        # RAG pipeline with chat context
        retrieved_docs = retrieve_docs(user_query, history=history)
        response = answer_query(
            documents=retrieved_docs,
            model=llm_model,
            query=user_query,
            history=history
        )

        # If backend returns dict, get ["content"]; else use as text
        ai_answer = response.get("content", response) if isinstance(response, dict) else response
        st.chat_message("AI Lawyer").write(ai_answer)

        # Append both user and AI turns to chat history
        st.session_state["chat_history"].append({"role": "user", "content": user_query})
        st.session_state["chat_history"].append({"role": "AI Lawyer", "content": ai_answer})
else:
    st.info("Please upload a PDF file to start chatting.")

