from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List, Optional
from motor.motor_asyncio import AsyncIOMotorClient
import google.generativeai as genai
from datetime import datetime
from bson import ObjectId
import os
from dotenv import load_dotenv
import json

load_dotenv()

app = FastAPI(title="Find AI - Educational Chatbot")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MONGODB_URL = os.getenv("MONGODB_URL", "mongodb://localhost:27017")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
genai.configure(api_key=GEMINI_API_KEY)

db_client = AsyncIOMotorClient(MONGODB_URL)
db = db_client.findai
chats_collection = db.chats
messages_collection = db.messages
files_collection = db.files

class ChatCreate(BaseModel):
    title: str
    curriculum: str = "CBSE"
    language: str = "English"

class Chat(BaseModel):
    id: str
    title: str
    curriculum: str
    language: str
    created_at: datetime
    updated_at: datetime

class MessageCreate(BaseModel):
    content: str
    role: str

class Message(BaseModel):
    id: str
    chat_id: str
    role: str
    content: str
    metadata: Optional[dict] = None
    created_at: datetime

class Question(BaseModel):
    type: str
    question: str
    options: Optional[List[str]] = None
    answer: str

class AIResponse(BaseModel):
    content: str
    has_notes: bool = False
    notes: Optional[List[str]] = None
    has_questions: bool = False
    questions: Optional[List[Question]] = None
    follow_up_actions: Optional[List[str]] = None

def serialize_doc(doc):
    if doc:
        doc["id"] = str(doc.pop("_id"))
        if "created_at" in doc:
            doc["created_at"] = doc["created_at"].isoformat()
        if "updated_at" in doc:
            doc["updated_at"] = doc["updated_at"].isoformat()
    return doc

async def generate_ai_response(user_message: str, curriculum: str, language: str, 
                               file_context: str = "", previous_messages: List = []):
    system_prompt = f"""You are Find AI, an intelligent educational chatbot that acts as a virtual study companion for students and a teaching assistant for teachers.

Rules:
1. Always explain concepts in simple, clear language suitable for students.
2. Align answers with {curriculum} curriculum when specified.
3. Generate notes in bullet points when asked for summaries.
4. Support {language} language responses.
5. Be polite, encouraging, and motivating like a helpful teacher.
6. If a question is unclear, ask for clarification instead of guessing.
7. Always give examples when possible to make learning practical.
8. For teachers, support quiz/test generation (MCQs, short answers, true/false).

{f'File context available: {file_context}' if file_context else ''}

Respond with JSON in this exact format:
{{
  "content": "Your main response text",
  "has_notes": true/false,
  "notes": ["bullet point 1", "bullet point 2"] (if has_notes is true),
  "has_questions": true/false,
  "questions": [
    {{
      "type": "mcq|short|true_false",
      "question": "Question text",
      "options": ["option1", "option2", "option3", "option4"] (for mcq only),
      "answer": "correct answer"
    }}
  ] (if has_questions is true),
  "follow_up_actions": ["Generate practice quiz", "Download notes"] (optional)
}}"""

    model = genai.GenerativeModel('gemini-1.5-flash')
    
    messages_context = "\n".join([f"{msg['role']}: {msg['content']}" for msg in previous_messages[-6:]])
    full_prompt = f"{system_prompt}\n\nConversation history:\n{messages_context}\n\nUser: {user_message}"
    
    response = model.generate_content(full_prompt)
    response_text = response.text
    
    if response_text.startswith("```json"):
        response_text = response_text[7:]
    if response_text.endswith("```"):
        response_text = response_text[:-3]
    response_text = response_text.strip()
    
    try:
        ai_data = json.loads(response_text)
        return AIResponse(**ai_data)
    except:
        return AIResponse(content=response_text)

@app.get("/")
async def read_root():
    return FileResponse("static/index.html")

@app.get("/api/chats")
async def get_chats():
    chats = []
    async for chat in chats_collection.find().sort("updated_at", -1):
        chats.append(serialize_doc(chat))
    return chats

@app.post("/api/chats")
async def create_chat(chat: ChatCreate):
    now = datetime.utcnow()
    chat_doc = {
        "title": chat.title,
        "curriculum": chat.curriculum,
        "language": chat.language,
        "created_at": now,
        "updated_at": now
    }
    result = await chats_collection.insert_one(chat_doc)
    chat_doc["_id"] = result.inserted_id
    return serialize_doc(chat_doc)

@app.get("/api/chats/{chat_id}")
async def get_chat(chat_id: str):
    chat = await chats_collection.find_one({"_id": ObjectId(chat_id)})
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    return serialize_doc(chat)

@app.delete("/api/chats/{chat_id}")
async def delete_chat(chat_id: str):
    await messages_collection.delete_many({"chat_id": chat_id})
    await files_collection.delete_many({"chat_id": chat_id})
    result = await chats_collection.delete_one({"_id": ObjectId(chat_id)})
    if result.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Chat not found")
    return {"message": "Chat deleted successfully"}

@app.get("/api/chats/{chat_id}/messages")
async def get_messages(chat_id: str):
    messages = []
    async for message in messages_collection.find({"chat_id": chat_id}).sort("created_at", 1):
        messages.append(serialize_doc(message))
    return messages

@app.post("/api/chats/{chat_id}/messages")
async def send_message(chat_id: str, message: MessageCreate):
    chat = await chats_collection.find_one({"_id": ObjectId(chat_id)})
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    
    user_message_doc = {
        "chat_id": chat_id,
        "role": message.role,
        "content": message.content,
        "metadata": None,
        "created_at": datetime.utcnow()
    }
    user_result = await messages_collection.insert_one(user_message_doc)
    user_message_doc["_id"] = user_result.inserted_id
    
    if message.role == "user":
        previous_messages = []
        async for msg in messages_collection.find({"chat_id": chat_id}).sort("created_at", 1).limit(6):
            previous_messages.append({"role": msg["role"], "content": msg["content"]})
        
        file_context = ""
        async for file in files_collection.find({"chat_id": chat_id}):
            if file.get("extracted_text"):
                file_context += f"{file['original_name']}: {file['extracted_text']}\n\n"
        
        ai_response = await generate_ai_response(
            message.content,
            chat["curriculum"],
            chat["language"],
            file_context,
            previous_messages
        )
        
        ai_message_doc = {
            "chat_id": chat_id,
            "role": "assistant",
            "content": ai_response.content,
            "metadata": {
                "has_notes": ai_response.has_notes,
                "notes": ai_response.notes,
                "has_questions": ai_response.has_questions,
                "questions": [q.dict() for q in ai_response.questions] if ai_response.questions else None,
                "follow_up_actions": ai_response.follow_up_actions
            },
            "created_at": datetime.utcnow()
        }
        ai_result = await messages_collection.insert_one(ai_message_doc)
        ai_message_doc["_id"] = ai_result.inserted_id
        
        await chats_collection.update_one(
            {"_id": ObjectId(chat_id)},
            {"$set": {"updated_at": datetime.utcnow()}}
        )
        
        return {
            "user_message": serialize_doc(user_message_doc),
            "ai_message": serialize_doc(ai_message_doc)
        }
    
    return {"message": serialize_doc(user_message_doc)}

@app.post("/api/chats/{chat_id}/upload")
async def upload_files(chat_id: str, files: List[UploadFile] = File(...)):
    uploaded_files = []
    
    for file in files:
        content = await file.read()
        extracted_text = ""
        
        if file.content_type == "text/plain":
            extracted_text = content.decode('utf-8')
        else:
            extracted_text = "File uploaded but text extraction not available for this type. Please describe the content."
        
        file_doc = {
            "chat_id": chat_id,
            "filename": file.filename,
            "original_name": file.filename,
            "mime_type": file.content_type,
            "size": str(len(content)),
            "extracted_text": extracted_text,
            "uploaded_at": datetime.utcnow()
        }
        result = await files_collection.insert_one(file_doc)
        file_doc["_id"] = result.inserted_id
        uploaded_files.append(serialize_doc(file_doc))
    
    return {"message": "Files uploaded successfully", "files": uploaded_files}

app.mount("/static", StaticFiles(directory="static"), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5000)
