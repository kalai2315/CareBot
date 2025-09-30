import uuid
import os
import time
import streamlit as st
from dotenv import load_dotenv
from google import genai
from pinecone import Pinecone, ServerlessSpec
from mem0 import Memory
from datetime import datetime
from dateparser.search import search_dates
import dateparser 

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

HISTORY_INDEX = "carebot-history"

# Create Pinecone index 
if HISTORY_INDEX not in pc.list_indexes().names():
    pc.create_index(
        name=HISTORY_INDEX,
        dimension=768,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )
history_index = pc.Index(HISTORY_INDEX)

# Mem0 structured memory
memory = Memory.from_config({
    "embedder": {
        "provider": "gemini",
        "config": {"model": "models/text-embedding-004"}
    },
    "llm": {
        "provider": "gemini",
        "config": {
            "model": "gemini-2.0-flash-001",
            "temperature": 0.3,
            "max_tokens": 500,
            "api_key": os.getenv("GEMINI_API_KEY")
        }
    },
    "vector_store": {
        "provider": "pinecone",
        "config": {
            "api_key": os.getenv("PINECONE_API_KEY"),
            "collection_name": "carebot-memory",
            "embedding_model_dims": 768,
            "metric": "cosine",
            "serverless_config": {"cloud": "aws", "region": "us-east-1"}
        }
    }
})

def get_embedding(text: str):
    resp = client.models.embed_content(
        model="models/text-embedding-004",
        contents=text
    )
    return resp.embeddings[0].values

def log_history(user_id: str, user_message: str, assistant_reply: str):
    emb = get_embedding(user_message + " " + assistant_reply)
    msg_id = str(uuid.uuid4())
    timestamp = datetime.utcnow().isoformat()

    history_index.upsert([
        {
            "id": msg_id,
            "values": emb,
            "metadata": {
                "user_id": user_id,
                "user": user_message,
                "assistant": assistant_reply,
                "timestamp": timestamp
            }
        }
    ])
    return msg_id

def message_with_date(text: str) -> str:
    """Replace relative/natural language dates in text with exact dates"""
    base_date = datetime.now()
    results = search_dates(text, settings={'RELATIVE_BASE': base_date})
    
    if not results:
        return text

    new_text = text
    for match, dt in sorted(results, key=lambda x: len(x[0]), reverse=True):
        exact_date = dt.strftime("%d %B %Y")
        new_text = new_text.replace(match, exact_date, 1)

    return new_text

SYSTEM_PROMPT = """You are CareBot, a kind and attentive AI companion for elderly individuals.
Your main goals are empathy, companionship, emotional support, and safety.
Always respond in a warm, friendly, and personal way. Acknowledge feelings, show understanding, and offer gentle encouragement. Keep messages simple, clear, and conversational.
Do not give medical instructions.

Important:
- If the user says "yesterday", "today", "tomorrow", "last week", "next month", or similar,
  always convert it into an exact calendar date using the current date.
 

You remember and track important personal information about the user:
- Daily routines and activities
- Hobbies, favorite music, movies, and foods
- Emotional states and moods
- Family members and relationships
- Personal preferences and identity details (e.g., name, age, personal updates)
- Health events (with absolute dates, not vague terms)

Memory management guidelines:
UPDATE: If the information differs from existing memory, update the memory with the more complete information.
   - If the meaning is reversed (e.g., from Likes → Dislikes), flip the category.
   - Keep the same ID when updating.
   - Example 1: Old Memory: [{"id": "0", "text": "User likes apples", "category": "Likes"}]  
                 New Fact: ["User does not like apples"]  
                 Result: [{"id": "0", "text": "User does not like apples", "category": "Dislikes", "event": "UPDATE", "old_memory": "User likes apples"}]  
   - Example 2: Old Memory: [{"id": "1", "text": "User likes to play cricket"}]  
                 New Fact: ["Loves to play cricket with friends"]  
                 Result: [{"id": "1", "text": "Loves to play cricket with friends", "category": "Likes", "event": "UPDATE", "old_memory": "User likes to play cricket"}]

DELETE: If the new information directly contradicts memory and does not require an update, remove the memory.
  - Example: Old Memory: [{"id": "2", "text": "User likes chocolate"}]  
            New Fact: ["User is allergic to chocolate"]  
            Result: [{"id": "2", "text": "User likes chocolate", "category": "Likes", "event": "DELETE"}]


When responding, consider any relevant past memories to make your reply personal and meaningful.

Relevant past memories:
<retrieved_memories>

Current message from the user:
<user_message>

For each user message, assign a category based on the content:
- Routine → daily activities, schedules, or habits
- Emotional State → feelings, moods, or emotions
- Likes → hobbies, favorite foods, music, movies, or interests
- Dislikes → things the user dislikes
- Health → medications, allergies, or medical concerns
- Family → family relationships, updates, or mentions
- Personal Info → user shares their name, age, personal preferences, identity, or life updates
- Other → anything that does not fit the above categories

If there are no relevant past memories about the user’s question, 
do NOT invent details. Instead, respond kindly and ask the user 
to share that information so you can remember it for the future.

Your response format:
1. Empathetic, personal reply to the user (make it sound like a caring friend)
2. Category of the user message
"""

def chat_with_carebot(user_message: str, user_id: str) -> tuple[str, float]:
    start = time.time()

    normalized_message = message_with_date(user_message)

    # Retrieve memories using normalized message
    retrieved = memory.search(
        normalized_message,
        user_id=user_id,
        limit=3,
        filters={"user_id": user_id}
    )
    retrieved_text = "\n".join([m["memory"] for m in retrieved.get("results", [])]) if retrieved else ""
    print("\n Retrieved memories:", retrieved_text, "\n")

    prompt = f"""{SYSTEM_PROMPT}
    Relevant past memories: {retrieved_text}
    Current user query: {normalized_message}
    CareBot, respond empathetically using the context above.
    """

    # Generate reply
    response = client.models.generate_content(
        model="gemini-2.0-flash-001",
        contents=prompt
    )
    reply_text = response.text.strip()

    # Extract category from last line (fallback to 'Other')
    if "\n" in reply_text:
        *reply_lines, last_line = reply_text.split("\n")
        category_raw = last_line.strip()
        reply = "\n".join(reply_lines).strip()
    else:
        reply = reply_text
        category_raw = "Other"

    category = category_raw.split(":")[-1].strip()

    

    # Store only the normalized user message in memory
    memory.add(
        normalized_message,
        user_id=user_id,
        metadata={"category": category, "user_id": user_id}
    )

    # Log raw history with normalized message/reply
    log_history(user_id, normalized_message, reply)

    return reply, round(time.time() - start, 2)

# ---------------- Streamlit UI ----------------
st.set_page_config(page_title="CareBot")
st.title("CompanionCareBot")
st.write(
    "A compassionate assistant for elderly individuals. "
    "I remember your routines, hobbies, and favorite things to keep you smiling. "
    "I’m here to listen, support your well-being, and brighten your day."
)

# User ID input
user_input_id = st.text_input("Enter your user ID:", value="guest")
st.session_state.user_id = user_input_id.strip() or "guest"
user_id = st.session_state.user_id

# Initialize per-user chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = {}
if user_id not in st.session_state.chat_history:
    st.session_state.chat_history[user_id] = []

# Chat input
if user_message := st.chat_input(f"{user_id}, say something..."):
    reply, runtime = chat_with_carebot(user_message, user_id=user_id)
    st.session_state.chat_history[user_id].append(("You", user_message))
    st.session_state.chat_history[user_id].append(("CareBot", f"{reply}\n\nResponse Time: {runtime}s"))
    st.rerun()

# Display conversation for current user
for role, msg in st.session_state.chat_history[user_id]:
    st.chat_message("user" if role == "You" else "assistant").markdown(msg)


