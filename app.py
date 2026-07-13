import streamlit as st
from chatbot import ask_question

st.set_page_config(
    page_title="FAQ Chatbot",
    page_icon="🤖"
)

st.title("🤖 RAG FAQ Chatbot")

question = st.text_input("Ask your question")

if st.button("Ask"):

    if question:

        answer = ask_question(question)

        st.write("### Answer")

        st.write(answer)