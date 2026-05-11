# ============================================================
# AI-POWERED ADMISSION DOCUMENT INGESTION SCRIPT
# ============================================================
#
# Instead of dumb character splitting,
# we send each page to xAI (Grok) and ask it to:
#
# 1. Split the page into meaningful chunks
# 2. Give each chunk a heading
# 3. Write a short summary for each chunk
#
# This produces SMART, SEMANTIC chunks
# that the retriever can match much better.
#
# ============================================================


# ============================================================
# INSTALL LIBRARIES
# ============================================================
#
# pip install pymupdf
# pip install chromadb
# pip install sentence-transformers
# pip install openai
#
# ============================================================


# ============================================================
# IMPORT LIBRARIES
# ============================================================

# pymupdf reads PDF files
import fitz

# chromadb is our vector database
import chromadb

# sentence transformer converts text into vectors
from sentence_transformers import SentenceTransformer

# openai SDK works with xAI
from openai import OpenAI

# json for parsing AI response
import json

# os for file path checking
import os


# ============================================================
# SETTINGS
# ============================================================

# path to your admission PDF file
PDF_PATH = "admission.pdf"

# folder where ChromaDB will be saved
# must match CHROMA_DIR in admission_chatbot.py
CHROMA_DIR = "./admission_chroma_db"

# collection name
# must match COLLECTION_NAME in admission_chatbot.py
COLLECTION_NAME = "admission_chunks"

# embedding model
EMBED_MODEL = "all-MiniLM-L6-v2"

# xAI API key (load from environment)
XAI_API_KEY = os.getenv("XAI_API_KEY")

# xAI base URL
XAI_BASE_URL = "https://api.x.ai/v1"

# xAI model
XAI_MODEL = "grok-3-mini"


# ============================================================
# CONNECT TO xAI
# ============================================================

xai_client = OpenAI(
    api_key=XAI_API_KEY,
    base_url=XAI_BASE_URL
)


# ============================================================
# STEP 1 - READ PDF
# ============================================================

def read_pdf(pdf_path: str):

    # --------------------------------------------------------
    # CHECK IF FILE EXISTS
    # --------------------------------------------------------

    if not os.path.exists(pdf_path):

        print(f"ERROR: File not found -> {pdf_path}")
        print("Please put your PDF in the same folder as this script.")
        exit()

    print(f"Reading PDF: {pdf_path}")

    # --------------------------------------------------------
    # OPEN PDF
    # --------------------------------------------------------

    doc = fitz.open(pdf_path)

    # --------------------------------------------------------
    # STORE ALL PAGES
    # --------------------------------------------------------

    pages = []

    # --------------------------------------------------------
    # LOOP THROUGH EACH PAGE
    # --------------------------------------------------------

    for page_num in range(len(doc)):

        page = doc[page_num]

        text = page.get_text().strip()

        # skip empty pages
        if not text:
            continue

        pages.append({
            "text": text,
            "page_num": page_num + 1
        })

    doc.close()

    print(f"Total pages read: {len(pages)}")

    return pages


# ============================================================
# STEP 2 - AI CHUNKING (ONE PAGE AT A TIME)
# ============================================================
#
# We send each page to Grok and ask it to:
#
# - Split into meaningful chunks
# - Give each chunk a heading
# - Write a short summary
#
# Returns structured JSON we can store directly
#
# ============================================================

def ai_chunk_page(page_text: str, page_num: int):

    # --------------------------------------------------------
    # PROMPT FOR GROK
    # --------------------------------------------------------

    prompt = f"""
You are a document processing assistant.

You will receive one page of a university admission document.

Your job is to split this page into meaningful chunks.

Rules:
- Each chunk should cover ONE complete idea or topic
- Do not split mid-sentence
- Each chunk should be 2 to 6 sentences long
- Give each chunk a short descriptive heading
- Write a one-sentence summary for each chunk

Return ONLY a JSON array. No explanation. No markdown. No extra text.

Format:
[
  {{
    "heading": "short heading here",
    "summary": "one sentence summary here",
    "content": "the actual chunk text here"
  }},
  ...
]

Page {page_num} Content:
{page_text}
"""

    # --------------------------------------------------------
    # CALL xAI
    # --------------------------------------------------------

    try:

        response = xai_client.chat.completions.create(

            model=XAI_MODEL,

            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        raw = response.choices[0].message.content.strip()

        # ----------------------------------------------------
        # CLEAN UP RESPONSE
        # ----------------------------------------------------
        #
        # Sometimes AI wraps JSON in markdown code blocks
        # We strip those out
        #
        # ----------------------------------------------------

        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]

        raw = raw.strip()

        # ----------------------------------------------------
        # PARSE JSON
        # ----------------------------------------------------

        chunks = json.loads(raw)

        return chunks

    except Exception as e:

        # ----------------------------------------------------
        # FALLBACK
        # ----------------------------------------------------
        #
        # If AI fails for any reason,
        # store the whole page as one chunk
        #
        # ----------------------------------------------------

        print(f"  WARNING: AI chunking failed for page {page_num} -> {e}")
        print(f"  Falling back to storing full page as one chunk.")

        return [
            {
                "heading": f"Page {page_num}",
                "summary": f"Content from page {page_num}",
                "content": page_text
            }
        ]


# ============================================================
# STEP 3 - PROCESS ALL PAGES WITH AI
# ============================================================

def process_all_pages(pages: list):

    print("Sending pages to xAI for smart chunking...")
    print("(This may take a minute depending on document size)")
    print()

    all_chunks = []

    for page_data in pages:

        page_num = page_data["page_num"]
        page_text = page_data["text"]

        print(f"  Processing page {page_num}...")

        # get AI-generated chunks for this page
        chunks = ai_chunk_page(page_text, page_num)

        # attach page number to each chunk
        for chunk in chunks:
            chunk["page_num"] = page_num

        all_chunks.extend(chunks)

    print()
    print(f"Total AI-generated chunks: {len(all_chunks)}")

    return all_chunks


# ============================================================
# STEP 4 - EMBED AND STORE IN CHROMADB
# ============================================================

def store_in_chromadb(chunks: list):

    # --------------------------------------------------------
    # LOAD EMBEDDING MODEL
    # --------------------------------------------------------

    print("Loading embedding model...")

    embed_model = SentenceTransformer(EMBED_MODEL)

    # --------------------------------------------------------
    # CONNECT TO CHROMADB
    # --------------------------------------------------------

    print("Connecting to ChromaDB...")

    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # --------------------------------------------------------
    # DELETE OLD COLLECTION IF EXISTS
    # --------------------------------------------------------

    try:
        client.delete_collection(name=COLLECTION_NAME)
        print("Deleted old collection.")
    except:
        pass

    # --------------------------------------------------------
    # CREATE FRESH COLLECTION
    # --------------------------------------------------------

    collection = client.create_collection(name=COLLECTION_NAME)

    print("Storing chunks in ChromaDB...")

    # --------------------------------------------------------
    # PROCESS IN BATCHES OF 50
    # --------------------------------------------------------

    BATCH_SIZE = 50

    for batch_start in range(0, len(chunks), BATCH_SIZE):

        batch = chunks[batch_start : batch_start + BATCH_SIZE]

        texts = []
        embeddings = []
        metadatas = []
        ids = []

        for i, chunk in enumerate(batch):

            global_index = batch_start + i

            # ------------------------------------------------
            # TEXT TO EMBED
            # ------------------------------------------------
            #
            # We embed heading + summary + content together
            #
            # This is called "enriched embedding"
            #
            # Heading and summary give the embedding
            # more context, making retrieval much more accurate
            #
            # ------------------------------------------------

            text_to_embed = f"""
Heading: {chunk.get('heading', '')}
Summary: {chunk.get('summary', '')}
Content: {chunk.get('content', '')}
""".strip()

            # store only raw content as the document
            texts.append(chunk.get("content", ""))

            # embed the enriched version
            vector = embed_model.encode(text_to_embed).tolist()
            embeddings.append(vector)

            # store heading and summary as metadata
            metadatas.append({
                "heading": chunk.get("heading", ""),
                "summary": chunk.get("summary", ""),
                "page_start": chunk.get("page_num", 0),
                "page_end": chunk.get("page_num", 0)
            })

            ids.append(f"chunk_{global_index}")

        # ----------------------------------------------------
        # ADD BATCH TO CHROMADB
        # ----------------------------------------------------

        collection.add(
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )

        print(f"  Stored chunks {batch_start + 1} to {batch_start + len(batch)}")

    print(f"\nDone! {len(chunks)} chunks stored in ChromaDB.")
    print(f"Database saved at: {CHROMA_DIR}")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("  AI-POWERED ADMISSION DOCUMENT INGESTION")
    print("  Using xAI (Grok) for smart chunking")
    print("=" * 60)
    print()

    # step 1 - read PDF
    pages = read_pdf(PDF_PATH)
    print()

    # step 2 + 3 - AI chunking
    chunks = process_all_pages(pages)
    print()

    # step 4 - embed and store
    store_in_chromadb(chunks)
    print()

    print("=" * 60)
    print("  Ingestion complete!")
    print("  You can now run: python admission_chatbot.py")
    print("=" * 60)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()