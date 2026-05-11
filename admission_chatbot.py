# ============================================================
# AGENTIC RAG - UNIVERSITY ADMISSION CHATBOT
# ============================================================
#
# This chatbot uses:
#
# 1. xAI (Grok) as the LLM
# 2. ChromaDB as vector database
# 3. SentenceTransformers for embeddings
# 4. LangGraph for agent workflow
# 5. LangChain @tool decorator for tool calling
#
# The LLM itself decides:
#
# - Should I use retriever tool?
# - Should I answer directly?
# - Should I refuse?
#
# This is REAL AGENTIC AI.
#
# ============================================================


# ============================================================
# INSTALL LIBRARIES
# ============================================================
#
# Run these commands in terminal FIRST:
#
# pip install chromadb
# pip install sentence-transformers
# pip install langchain
# pip install langgraph
# pip install openai          <-- xAI uses OpenAI-compatible SDK
#
# ============================================================


# ============================================================
# HOW TO RUN THIS APP
# ============================================================
#
# Save file as:
#
# admission_chatbot.py
#
# Then run:
#
# python admission_chatbot.py
#
# ============================================================


# ============================================================
# IMPORT LIBRARIES
# ============================================================

# sentence transformer converts text into embeddings
from sentence_transformers import SentenceTransformer

# chromadb is our vector database
import chromadb

# openai SDK works with xAI (same interface)
from openai import OpenAI

# tool decorator from langchain
from langchain.tools import tool

# langgraph for building AI agent workflow
from langgraph.graph import StateGraph, END

# TypedDict for defining state structure
from typing import TypedDict


# ============================================================
# SETTINGS
# ============================================================

# folder path where ChromaDB is saved on disk
CHROMA_DIR = "./admission_chroma_db"

# collection name inside ChromaDB
COLLECTION_NAME = "admission_chunks"

# embedding model name
# converts text into vectors
EMBED_MODEL = "all-MiniLM-L6-v2"

# paste your xAI API key here (load from environment)
import os
XAI_API_KEY = os.getenv("XAI_API_KEY")

# xAI base URL (OpenAI-compatible)
XAI_BASE_URL = "https://api.x.ai/v1"

# xAI model name
XAI_MODEL = "grok-3-mini"

# how many chunks to retrieve from ChromaDB
TOP_K = 3


# ============================================================
# LOAD RESOURCES
# ============================================================
#
# We load everything once at startup.
# No need to reload on every message.
#
# ============================================================

def load_resources():

    # --------------------------------------------------------
    # LOAD EMBEDDING MODEL
    # --------------------------------------------------------
    #
    # This model converts text into vectors
    #
    # Example:
    #
    # "what are the admission requirements"
    #
    # becomes:
    #
    # [0.12, -0.55, 0.87, ...]
    #
    # --------------------------------------------------------

    print("Loading embedding model...")

    embed_model = SentenceTransformer(EMBED_MODEL)

    # --------------------------------------------------------
    # CONNECT TO CHROMADB
    # --------------------------------------------------------
    #
    # PersistentClient reads database from disk
    #
    # --------------------------------------------------------

    print("Connecting to ChromaDB...")

    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # --------------------------------------------------------
    # OPEN COLLECTION
    # --------------------------------------------------------
    #
    # collection is like a table in the database
    #
    # --------------------------------------------------------

    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    # --------------------------------------------------------
    # CONNECT TO xAI (Grok)
    # --------------------------------------------------------
    #
    # xAI uses the same interface as OpenAI
    # We just change the base_url and api_key
    #
    # --------------------------------------------------------

    print("Connecting to xAI (Grok)...")

    xai_client = OpenAI(
        api_key=XAI_API_KEY,
        base_url=XAI_BASE_URL
    )

    print("All resources loaded.\n")

    return embed_model, collection, xai_client


# ============================================================
# LOAD ALL RESOURCES AT STARTUP
# ============================================================

embed_model, collection, xai_client = load_resources()


# ============================================================
# CREATE RETRIEVER TOOL
# ============================================================
#
# IMPORTANT:
#
# This is the TOOL our AGENT can use.
#
# The agent decides:
#
# "Should I use this tool?"
#
# This is REAL TOOL CALLING.
#
# ============================================================

@tool
def retriever_tool(question: str):

    """
    Search relevant university admission information
    from the admission policy document
    """

    # --------------------------------------------------------
    # CONVERT QUESTION INTO VECTOR
    # --------------------------------------------------------
    #
    # Example:
    #
    # "what is the merit criteria"
    #
    # becomes vector numbers
    #
    # --------------------------------------------------------

    question_vector = embed_model.encode(question).tolist()

    # --------------------------------------------------------
    # SEARCH CHROMADB
    # --------------------------------------------------------
    #
    # ChromaDB compares:
    #
    # user question vector
    #
    # with:
    #
    # all stored chunk vectors
    #
    # Then returns most similar chunks
    #
    # --------------------------------------------------------

    results = collection.query(

        # vector of user question
        query_embeddings=[question_vector],

        # top matching chunks
        n_results=TOP_K,

        # what data we want returned
        include=["documents", "metadatas"]
    )

    # --------------------------------------------------------
    # GET RETRIEVED CHUNKS
    # --------------------------------------------------------

    chunks = results["documents"][0]

    # --------------------------------------------------------
    # GET METADATA
    # --------------------------------------------------------
    #
    # metadata can contain:
    #
    # heading
    # page number
    # summary
    # keywords
    #
    # --------------------------------------------------------

    metadatas = results["metadatas"][0]

    # --------------------------------------------------------
    # STORE FORMATTED CONTEXT
    # --------------------------------------------------------

    context_parts = []

    # --------------------------------------------------------
    # LOOP THROUGH RETRIEVED CHUNKS
    # --------------------------------------------------------

    for i, (chunk, meta) in enumerate(

        zip(chunks, metadatas),

        start=1
    ):

        # ----------------------------------------------------
        # CREATE READABLE CONTEXT
        # ----------------------------------------------------

        context_parts.append(

            f"""
Chunk {i}

Heading:
{meta.get('heading', '')}

Summary:
{meta.get('summary', '')}

Pages:
{meta.get('page_start', '')} - {meta.get('page_end', '')}

Content:
{chunk}
"""
        )

    # --------------------------------------------------------
    # COMBINE ALL CHUNKS
    # --------------------------------------------------------

    context = "\n".join(context_parts)

    # --------------------------------------------------------
    # RETURN CONTEXT
    # --------------------------------------------------------

    return context


# ============================================================
# DEFINE AGENT STATE
# ============================================================
#
# State = shared memory between graph nodes
#
# ============================================================

class AgentState(TypedDict):

    # user message
    user_input: str

    # final response
    response: str


# ============================================================
# AGENT NODE
# ============================================================
#
# THIS IS THE AI BRAIN
#
# The AI decides:
#
# - Use tool?
# - Answer directly?
# - Refuse?
#
# WITHOUT HARDCODED LOGIC
#
# ============================================================

def agent_node(state: AgentState):

    # --------------------------------------------------------
    # GET USER INPUT
    # --------------------------------------------------------

    user_input = state["user_input"]

    # ========================================================
    # SYSTEM PROMPT
    # ========================================================
    #
    # This prompt TEACHES the AI:
    #
    # HOW TO THINK
    # HOW TO BEHAVE
    # WHEN TO USE TOOLS
    #
    # ========================================================

    system_prompt = f"""
You are an intelligent University Admission Assistant.

You have access to ONE TOOL:

Tool Name:
retriever_tool

Tool Purpose:
Search the university admission policy document
for accurate information.

====================================================

YOUR RULES:

1. If user greets:
   - Reply warmly
   - DO NOT use retriever tool

2. If question is related to:
   - admission requirements
   - merit criteria
   - deadlines
   - fee structure
   - programs offered
   - eligibility
   - documents required
   - entry test
   - interview process
   - scholarships
   - hostel
   - campus information

   THEN:
   - USE retriever_tool

3. If question is unrelated to admissions:
   - Politely refuse
   - Say you only answer university admission questions

4. Never make up information

====================================================

IMPORTANT:

If you want to use the tool,
reply ONLY in this format:

USE_TOOL: user_question

Example:
USE_TOOL: what are the merit criteria for CS program

====================================================

User Message:
{user_input}
"""

    # --------------------------------------------------------
    # SEND PROMPT TO xAI (Grok)
    # --------------------------------------------------------
    #
    # Grok now THINKS and decides:
    #
    # - greeting?
    # - use tool?
    # - off-topic?
    #
    # --------------------------------------------------------

    decision_response = xai_client.chat.completions.create(

        model=XAI_MODEL,

        messages=[
            {
                "role": "user",
                "content": system_prompt
            }
        ]
    )

    # --------------------------------------------------------
    # GET AI DECISION TEXT
    # --------------------------------------------------------

    decision_text = decision_response.choices[0].message.content.strip()

    # ========================================================
    # TOOL CALLING LOGIC
    # ========================================================
    #
    # If AI says:
    #
    # USE_TOOL: question
    #
    # then we call retriever tool
    #
    # ========================================================

    if decision_text.startswith("USE_TOOL:"):

        # ----------------------------------------------------
        # EXTRACT TOOL QUESTION
        # ----------------------------------------------------

        tool_question = decision_text.replace(

            "USE_TOOL:",
            ""

        ).strip()

        # ----------------------------------------------------
        # CALL RETRIEVER TOOL
        # ----------------------------------------------------

        retrieved_context = retriever_tool.invoke(tool_question)

        # ====================================================
        # FINAL ANSWER PROMPT
        # ====================================================
        #
        # Now we give retrieved chunks to Grok
        #
        # ====================================================

        final_prompt = f"""
You are a University Admission Assistant.

Answer ONLY from the retrieved context below.

If the answer is not available in context, say:
"I could not find this information in the admission document."

Retrieved Context:
{retrieved_context}

User Question:
{tool_question}

Answer:
"""

        # ----------------------------------------------------
        # GENERATE FINAL ANSWER
        # ----------------------------------------------------

        final_response = xai_client.chat.completions.create(

            model=XAI_MODEL,

            messages=[
                {
                    "role": "user",
                    "content": final_prompt
                }
            ]
        )

        # ----------------------------------------------------
        # RETURN FINAL RESPONSE
        # ----------------------------------------------------

        return {

            "response": final_response.choices[0].message.content
        }

    # ========================================================
    # DIRECT RESPONSE
    # ========================================================
    #
    # greeting OR refusal
    #
    # ========================================================

    else:

        return {

            "response": decision_text
        }


# ============================================================
# CREATE LANGGRAPH WORKFLOW
# ============================================================
#
# LangGraph controls AI workflow
#
# ============================================================

workflow = StateGraph(AgentState)

# ------------------------------------------------------------
# ADD NODE
# ------------------------------------------------------------
#
# node = one AI step
#
# ------------------------------------------------------------

workflow.add_node(

    "agent",

    agent_node
)

# ------------------------------------------------------------
# SET STARTING NODE
# ------------------------------------------------------------

workflow.set_entry_point("agent")

# ------------------------------------------------------------
# AFTER AGENT -> END
# ------------------------------------------------------------

workflow.add_edge(

    "agent",

    END
)

# ------------------------------------------------------------
# COMPILE GRAPH
# ------------------------------------------------------------
#
# compile converts workflow into runnable app
#
# ------------------------------------------------------------

app_graph = workflow.compile()


# ============================================================
# CLI CHAT LOOP
# ============================================================
#
# No Streamlit.
# No browser.
# Just terminal input/output.
#
# ============================================================

def main():

    # --------------------------------------------------------
    # WELCOME MESSAGE
    # --------------------------------------------------------

    print("=" * 60)
    print("  UNIVERSITY ADMISSION CHATBOT")
    print("  Powered by xAI (Grok) + LangGraph + ChromaDB")
    print("=" * 60)
    print()
    print("Assalam o Alaikum!")
    print("I am your University Admission Assistant.")
    print("Ask me anything about admissions.")
    print()
    print("Type 'exit' or 'quit' to stop.")
    print("-" * 60)
    print()

    # ========================================================
    # CHAT LOOP
    # ========================================================
    #
    # Keeps running until user types exit
    #
    # ========================================================

    while True:

        # ----------------------------------------------------
        # GET USER INPUT
        # ----------------------------------------------------

        user_input = input("You: ").strip()

        # ----------------------------------------------------
        # CHECK IF USER WANTS TO EXIT
        # ----------------------------------------------------

        if user_input.lower() in ["exit", "quit", "bye"]:

            print()
            print("Bot: Thank you! Best of luck with your admission. Goodbye!")
            break

        # ----------------------------------------------------
        # SKIP EMPTY INPUT
        # ----------------------------------------------------

        if not user_input:

            continue

        # ----------------------------------------------------
        # RUN LANGGRAPH AGENT
        # ----------------------------------------------------

        print()
        print("Bot: Thinking...")
        print()

        result = app_graph.invoke({

            "user_input": user_input
        })

        # ----------------------------------------------------
        # GET FINAL ANSWER
        # ----------------------------------------------------

        answer = result["response"]

        # ----------------------------------------------------
        # DISPLAY ANSWER
        # ----------------------------------------------------

        print(f"Bot: {answer}")
        print()
        print("-" * 60)
        print()


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    main()