# CompanionCareBot 

A compassionate AI assistant built with Streamlit, Gemini LLM, Pinecone, and Mem0 to provide empathetic companionship for elderly individuals.
The bot remembers user routines, hobbies, preferences, and important personal details, making conversations warm and personalized.

### Features

Empathetic Conversations – Replies in a kind, supportive, and friendly manner.

Structured Memory with Mem0 – Remembers user routines, hobbies, likes, dislikes, and family details.

Long-term Storage with Pinecone – Chat history and embeddings are stored/retrieved for personalization.

Date Normalization – Converts vague terms like "yesterday" or "next week" into exact calendar dates.

Fast and Interactive UI – Built using Streamlit for easy use.

### Tech Stack

Streamlit
 – UI for conversations

Google Gemini API
 – LLM & embeddings

Pinecone
 – Vector database for history & memory

Mem0
 – Structured memory management

dateparser
 – Natural language date handling

### Project Structure

.
├── carebot.py            # Main Streamlit app
├── requirements.txt  # Python dependencies
├── README.md 

### Create a Virtual Environment

python -m venv venv
source venv/bin/activate 

### Install Dependencies

mem0
pinecone
pinecone-text
dateparser
google-generativeai
python-dotenv

### Set Environment Variables

GEMINI_API_KEY=your_gemini_api_key
PINECONE_API_KEY=your_pinecone_api_key

### Run the Application

streamlit run carebot.py

### Usage

Open the Streamlit app in your browser.

Enter your User ID (to keep personalized memory).

Start chatting with CareBot.

The bot remembers your preferences, hobbies, routines, and moods across sessions.

### Example Conversation

You: I usually go for a walk in the evening.  
CareBot: That’s wonderful! Evening walks are such a refreshing way to stay active.

Later, CareBot will remember this routine and bring it up naturally in future conversations.

![alt text](image.png)
