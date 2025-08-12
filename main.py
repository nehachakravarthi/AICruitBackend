# Description:
# yet to integrate ui, video capture, multi speaker detection

import os
import json
import re
import uuid
import pdfplumber
import docx
import chromadb
import networkx as nx
import google.generativeai as genai
import base64 # Still needed for other potential base64 uses, but not audio
import asyncio
import io # Still needed for other potential IO operations, but not audio
from datetime import datetime, timezone
from contextlib import asynccontextmanager
from typing import Optional, Dict, Any
from sqlmodel import Field, SQLModel, create_engine, Session, select
from fastapi import (
    FastAPI, WebSocket, Query, Depends, HTTPException, status, Header, UploadFile, File, WebSocketDisconnect
)
from fastapi.middleware.cors import CORSMiddleware
from google.oauth2 import id_token
from google.auth.transport import requests as grequests
from fastapi.security.utils import get_authorization_scheme_param

# Removed whisper and pydub imports as they are no longer needed for transcription
# import whisper
# from pydub import AudioSegment
# import numpy as np

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "AIzaSyDVG8nbBw2GJUXkQHc6Sn0ZB4yP9ThLuZU")
genai.configure(api_key=GEMINI_API_KEY)
gemini_model = genai.GenerativeModel('models/gemini-2.0-flash-lite')

# Removed whisper model loading as it's not used for this transcription method
# try:
#     whisper_model = whisper.load_model("base")
#     print("OpenAI Whisper model loaded successfully.")
# except Exception as e:
#     print(f"Error loading OpenAI Whisper model: {e}")
#     print("Please ensure you have installed `openai-whisper` and `ffmpeg` is in your PATH if you encounter audio processing issues.")
#     whisper_model = None

DATABASE_URL = "sqlite:///./interview_questions.db"
engine = create_engine(DATABASE_URL, echo=False, connect_args={"check_same_thread": False})

def create_db_and_tables():
    SQLModel.metadata.create_all(engine)

def get_session():
    with Session(engine) as session:
        yield session

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Application startup: Creating database tables...")
    create_db_and_tables()
    yield
    print("Application shutdown: Cleaning up resources...")

app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection("questions")

os.makedirs("logs", exist_ok=True)
QUESTION_LOG_FILE = "logs/questions.log"
concept_graph = nx.DiGraph()
concept_graph.add_edges_from([
    ("Variables", "Control Flow"),
    ("Control Flow", "Loops"),
    ("Loops", "Recursion"),
    ("Recursion", "Dynamic Programming"),
    ("Arrays", "Linked Lists"),
    ("Linked Lists", "Trees"),
    ("Trees", "Graphs"),
    ("Python", "Django"),
    ("Python", "Flask"),
    ("Java", "Spring Boot"),
    ("DBMS","SQL"),
    ("Functions", "Higher Order Functions"),
    ("Higher Order Functions", "Closures"),
    ("Object-Oriented Programming", "Inheritance"),
    ("Object-Oriented Programming", "Polymorphism"),
    ("Functional Programming", "Pure Functions"),
    ("Functional Programming", "Immutability"),
    ("Immutability", "Concurrency"),
    ("Sorting", "Binary Search"),
    ("Binary Search", "Divide and Conquer"),
    ("Divide and Conquer", "Merge Sort"),
    ("Stacks", "Expression Evaluation"),
    ("Queues", "BFS"),
    ("Trees", "Binary Search Trees"),
    ("Graphs", "Dijkstra's Algorithm"),
    ("Graphs", "Topological Sorting"),
    ("Hashing", "Hash Maps"),
    ("Hash Maps", "LRU Cache"),
    ("Tries", "Autocomplete"),
    ("JavaScript", "Node.js"),
    ("JavaScript", "React"),
    ("React", "Redux"),
    ("HTML", "CSS"),
    ("CSS", "Flexbox"),
    ("CSS", "Grid"),
    ("C", "Pointers"),
    ("C++", "STL"),
    ("C++", "OOP"),
    ("Rust", "Ownership"),
    ("Kotlin", "Android Development"),
    ("Operating Systems", "Processes"),
    ("Processes", "Threads"),
    ("Threads", "Synchronization"),
    ("Synchronization", "Deadlock"),
    ("Networking", "HTTP"),
    ("HTTP", "REST APIs"),
    ("REST APIs", "JWT Authentication"),
    ("Docker", "Kubernetes"),
    ("Databases", "Transactions"),
    ("Transactions", "ACID Properties"),
    ("ACID Properties", "CAP Theorem"),
    ("Data Analysis", "Pandas"),
    ("Pandas", "Data Cleaning"),
    ("Data Cleaning", "Feature Engineering"),
    ("NumPy", "Matrix Operations"),
    ("Matrix Operations", "Linear Regression"),
    ("Linear Regression", "Gradient Descent"),
    ("Gradient Descent", "Neural Networks"),
    ("Neural Networks", "CNN"),
    ("Neural Networks", "RNN"),
    ("RNN", "LSTM")
])
user_state: Dict[str, Dict[str, Any]] = {}
GOOGLE_CLIENT_ID = "976813130963-na4pn3vgb7i1i2hs3g2e09tb8vgi983j.apps.googleusercontent.com"

active_websockets: Dict[str, WebSocket] = {}

class AuthenticatedUser(SQLModel):
    user_id: str

async def verify_google_token(token: str) -> AuthenticatedUser:
    try:
        idinfo = id_token.verify_oauth2_token(token, grequests.Request(), GOOGLE_CLIENT_ID)
        user_id = idinfo.get("sub")
        if not user_id:
            raise HTTPException(status_code=401, detail="Invalid token payload")
        return AuthenticatedUser(user_id=user_id)
    except Exception as e:
        print("Token verification failed:", str(e))
        raise HTTPException(status_code=401, detail="Invalid Google token")

async def get_current_user(authorization: str = Header(None)):
    if not authorization:
        raise HTTPException(status_code=401, detail="Authorization header missing")
    scheme, token = get_authorization_scheme_param(authorization)
    if scheme.lower() != "bearer" or not token:
        raise HTTPException(status_code=401, detail="Invalid authentication scheme")
    return await verify_google_token(token)

class QuestionAnswerEntry(SQLModel, table=True):
    id: Optional[str] = Field(default_factory=lambda: str(uuid.uuid4()), primary_key=True)
    user_id: str
    skill: str
    level: str
    question_text: str
    expected_answer: Optional[str] = None
    user_speech_answer: Optional[str] = None # This will now store the browser's transcription
    is_correct: Optional[bool] = None
    clarity_score: Optional[int] = Field(default=None, ge=0, le=10)
    knowledge_score: Optional[int] = Field(default=None, ge=0, le=10)
    problem_solving_score: Optional[int] = Field(default=None, ge=0, le=10)
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

class QuestionRequest(SQLModel):
    skill: str = None
    level: str = None

# MODIFIED: AnswerSubmission now includes question_id
class AnswerSubmission(SQLModel):
    question_id: str # Added this field
    answer: str

# REMOVED: SpeechAnswerSubmission is no longer needed
# class SpeechAnswerSubmission(SQLModel):
#     question_id: str
#     audio_base64: str

user_resumes = {}

def store_question(question: str, skill: str, level: str):
    collection.add(
        documents=[question],
        ids=[str(uuid.uuid4())],
        metadatas=[{"skill": skill, "level": level}]
    )

def log_question(user_id: str, skill: str, level: str, question: str):
    log_entry = json.dumps({
        "user_id": user_id,
        "skill": skill,
        "level": level,
        "question": question
    })
    with open(QUESTION_LOG_FILE, "a", encoding="utf-8") as f:
        f.write(log_entry + "\n")

def extract_text_from_pdf(file):
    with pdfplumber.open(file.file) as pdf:
        return "\n".join([page.extract_text() or "" for page in pdf.pages])

def extract_text_from_docx(file):
    doc = docx.Document(file.file)
    return "\n".join([para.text for para in doc.paragraphs])

def extract_skills(text: str):
    known_skills = [
        "Python", "Java", "C", "C++", "C#", "JavaScript", "TypeScript", "Go", "Rust", "Ruby", "Kotlin", "Swift", "Scala", "Perl", "PHP", "R", "MATLAB",
        "HTML", "CSS", "React", "Angular", "Vue.js", "Next.js", "Node.js", "Express.js", "Bootstrap", "Tailwind", "jQuery",
        "Django", "Flask", "Spring Boot", "Hibernate", "ASP.NET", "Laravel", "TensorFlow", "PyTorch", "Keras", "Scikit-learn", "NumPy", "Pandas", "OpenCV",
        "SQL", "MySQL", "PostgreSQL", "MongoDB", "SQLite", "Oracle", "Redis", "Firebase",
        "Docker", "Kubernetes", "Jenkins", "Git", "GitHub", "GitLab", "Bitbucket", "CI/CD", "Ansible", "Terraform", "Vagrant", "Nginx",
        "AWS", "Azure", "GCP", "Heroku", "Netlify", "Vercel", "DigitalOcean",
        "Apache Spark", "Hadoop", "Kafka", "Airflow", "ETL", "Snowflake", "Redshift", "Data Lake", "Data Warehouse",
        "Excel", "Tableau", "Power BI", "Looker", "Jupyter", "Statistics", "Data Analysis", "Data Visualization", "Machine Learning", "Deep Learning",
        "OAuth", "JWT", "SSL", "HTTPS", "Encryption", "Penetration Testing", "OWASP", "Firewall",
        "Agile", "Scrum", "Kanban", "Communication", "Teamwork", "Leadership", "Problem Solving", "Critical Thinking", "Time Management",
        "Selenium", "JUnit", "Mocha", "Chai", "Cypress", "TestNG", "Postman", "Unit Testing", "Integration Testing",
        "React Native", "Flutter", "Android", "iOS", "Xcode", "SwiftUI", "Jetpack Compose",
        "Linux", "Bash", "Shell Scripting", "REST API", "GraphQL", "JSON", "WebSockets", "OpenAI", "LLM", "Prompt Engineering"
    ]
    return [skill for skill in known_skills if re.search(r"\b" + re.escape(skill) + r"\b", text, re.IGNORECASE)]

async def generate_question(user_id: str) -> tuple[str, Optional[str]]:
    user_data = user_resumes.get(user_id)
    if not user_data or not user_data.get("skills"):
        return "Please upload your resume to extract skills first.", None

    skills = user_data["skills"]

    state = user_state.get(user_id)
    if not state:
        state = {
            "skill_index": 0,
            "correct_streak": 0,
            "wrong_streak": 0,
            "level": "easy",
            "current_skill": skills[0] if skills else "General",
            "questions_asked": 0
        }
        user_state[user_id] = state
    
    if state.get("questions_asked", 0) >= 10:
        return "Interview completed! You have answered 10 questions.", None

    skill_index = state.get("skill_index", 0)
    current_skill = skills[skill_index % len(skills)] if skills else "General"
    state["skill_index"] = (skill_index + 1) % len(skills) if skills else 0
    state["current_skill"] = current_skill

    correct_streak = state.get("correct_streak", 0)
    wrong_streak = state.get("wrong_streak", 0)

    if correct_streak >= 3:
        level = "hard"
    elif wrong_streak >= 2:
        level = "easy"
    else:
        level = "medium"
    state["level"] = level

    prompt_question = (
        f"Generate a {level} difficulty interview question "
        f"on the topic '{current_skill}'. Make it clear and concise and make sure no coding questions should be asked and don't add # before the questions."
    )

    question_text = None
    expected_answer = None

    try:
        question_response = await gemini_model.generate_content_async(
            prompt_question,
            generation_config=genai.types.GenerationConfig(
                temperature=0.7,
                max_output_tokens=150,
            )
        )
        if question_response.text:
            question_text = question_response.text.strip()
        else:
            print(f"Gemini API returned no text content for question prompt: '{prompt_question}'")
            return "Could not generate question due to empty response from AI model.", None

        if question_text:
            answer_prompt = (
                f"Provide a concise, correct answer to the following interview question, "
                f"focusing on the topic '{current_skill}' at '{level}' difficulty. "
                f"Question: {question_text}"
            )
            expected_answer_response = await gemini_model.generate_content_async(
                answer_prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.3,
                    max_output_tokens=300,
                )
            )
            expected_answer = expected_answer_response.text.strip() if expected_answer_response.text else None

    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"❌ Gemini API error during question/answer generation: {e}")
        return f"Could not generate question on {current_skill} at {level} level.", None

    return question_text, expected_answer

async def validate_answer(question: str, answer: str, expected_answer: Optional[str] = None) -> dict:
    expected_answer_part = ""
    print('answer (from browser transcription):',answer) # Updated print statement
    if expected_answer:
        expected_answer_part = f"Expected Answer: {expected_answer}\n"

    prompt = (
        f"Question: {question}\n"
        f"{expected_answer_part}"
        f"Candidate's Answer: {answer}\n\n"
        "Evaluate the candidate's answer for the following criteria, providing a score out of 10 for each:\n"
        "- Clarity of answer (how easy it is to understand and free of ambiguity)\n"
        "- Extent of knowledge (how well the answer demonstrates understanding of the topic)\n"
        "- Problem-solving approach (if applicable, how well the answer addresses a problem or provides a solution)\n\n"
        "Format your response as a comma-separated list of key-value pairs: 'clarity: X, knowledge: Y, problem_solving: Z'. "
        "If a criterion is not applicable, assign 0. It is okay if the answer is a different version from the expected answer but the meaning should be similar"
    )
    try:
        response = await gemini_model.generate_content_async(
            prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=0.0,
                max_output_tokens=50,
            )
        )
        scores = {
            "clarity": None,
            "knowledge": None,
            "problem_solving": None
        }

        if response.text:
            parts = response.text.strip().lower().split(',')
            for part in parts:
                if ':' in part:
                    key, value_str = part.split(':')
                    key = key.strip()
                    try:
                        value = int(value_str.strip())
                        if key in scores:
                            scores[key] = max(0, min(10, value))
                    except ValueError:
                        print(f"Could not parse score value: {value_str}")
            return scores
        else:
            print(f"Gemini API returned no text content for validation prompt.")
            return {"clarity": 0, "knowledge": 0, "problem_solving": 0}
    except Exception as e:
        print(f"Gemini API error during answer validation: {e}")
        return {"clarity": 0, "knowledge": 0, "problem_solving": 0}

# REMOVED: transcribe_audio function is no longer needed
# async def transcribe_audio(audio_data: bytes) -> str:
#     # ... (removed logic)
#     pass

@app.get("/user_questions")
async def get_user_questions(
    user: AuthenticatedUser = Depends(get_current_user),
    session: Session = Depends(get_session)
):
    try:
        statement = select(QuestionAnswerEntry).where(QuestionAnswerEntry.user_id == user.user_id)
        user_entries = session.exec(statement).all()

        return {"user_questions": [entry.dict() for entry in user_entries], "user_id": user.user_id}
    except Exception as e:
        print(f"Error fetching user questions: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve user questions.")

@app.post("/question")
async def ask_question(
    q: QuestionRequest,
    user: AuthenticatedUser = Depends(get_current_user),
    session: Session = Depends(get_session)
):
    state = user_state.get(user.user_id)
    if not state:
        initial_skill = user_resumes.get(user.user_id, {}).get("skills", ["General"])[0]
        state = {
            "skill_index": 0,
            "correct_streak": 0,
            "wrong_streak": 0,
            "level": "easy",
            "current_skill": initial_skill,
            "questions_asked": 0
        }
        user_state[user.user_id] = state
    
    if state["questions_asked"] >= 10:
        return {"question_id": None, "question": "Interview completed! You have answered 10 questions."}

    question_text, expected_answer = await generate_question(user.user_id)
    if not question_text:
        raise HTTPException(status_code=500, detail="Failed to generate question.")
    
    state["questions_asked"] += 1

    current_skill = state.get("current_skill") or q.skill or "General"
    level = state.get("level") or q.level or "easy"

    new_entry = QuestionAnswerEntry(
        user_id=user.user_id,
        skill=current_skill,
        level=level,
        question_text=question_text,
        expected_answer=expected_answer
    )
    session.add(new_entry)
    session.commit()
    session.refresh(new_entry)

    entry_id = new_entry.id

    store_question(question_text, current_skill, level)
    log_question(user.user_id, current_skill, level, question_text)

    state["last_question"] = question_text
    state["last_question_id"] = entry_id
    state["expected_answer"] = expected_answer
    state.setdefault("history", []).append(question_text)

    return {"question_id": entry_id, "question": question_text, "questions_asked": state["questions_asked"]}

# MODIFIED: /answer endpoint now handles the browser's transcription
@app.post("/answer")
async def check_answer(
    ans: AnswerSubmission, # This now includes question_id from the frontend
    user: AuthenticatedUser = Depends(get_current_user),
    session: Session = Depends(get_session)
):
    state = user_state.get(user.user_id)
    # Check if the question_id received matches the last active question for the user
    if not state or state.get("last_question_id") != ans.question_id:
        raise HTTPException(status_code=400, detail="Invalid or expired question session for this ID.")

    question_id = ans.question_id # Use the question_id from the submitted data
    user_answer_text = ans.answer # This is the transcription from the browser

    # Retrieve the question entry from the database
    statement = select(QuestionAnswerEntry).where(
        QuestionAnswerEntry.id == question_id,
        QuestionAnswerEntry.user_id == user.user_id
    )
    question_entry = session.exec(statement).first()

    if not question_entry:
        raise HTTPException(status_code=404, detail="Question not found for this user.")

    question_text = question_entry.question_text
    expected_answer = question_entry.expected_answer

    # If expected_answer is missing, attempt to generate it (existing logic)
    if not expected_answer:
        print("Expected answer missing from DB, attempting to generate for validation.")
        quick_answer_prompt = f"Provide a concise, correct answer to: {question_text}"
        try:
            quick_answer_response = await gemini_model.generate_content_async(
                quick_answer_prompt,
                generation_config=genai.types.GenerationConfig(temperature=0.3, max_output_tokens=300)
            )
            expected_answer = quick_answer_response.text.strip()
            question_entry.expected_answer = expected_answer
            session.add(question_entry)
            session.commit()
            session.refresh(question_entry)
        except Exception as e:
            print(f"Error regenerating expected answer: {e}")
            expected_answer = "N/A" # Fallback if generation fails

    # Validate the answer using Gemini
    scores = await validate_answer(question_text, user_answer_text, expected_answer)
    is_correct_overall = scores.get("knowledge", 0) >= 7

    # Update the database entry with the browser's transcription and scores
    question_entry.user_speech_answer = user_answer_text # Store the browser's transcription here
    question_entry.is_correct = is_correct_overall
    question_entry.clarity_score = scores.get("clarity")
    question_entry.knowledge_score = scores.get("knowledge")
    question_entry.problem_solving_score = scores.get("problem_solving")
    session.add(question_entry)
    session.commit()
    session.refresh(question_entry)

    # Update user state for streak and skill progression (existing logic)
    if is_correct_overall:
        state['correct_streak'] = state.get('correct_streak', 0) + 1
        state['wrong_streak'] = 0
        current_skill = state.get('current_skill')
        next_skills = list(concept_graph.successors(current_skill)) if current_skill else []
        if next_skills:
            state['current_skill'] = next_skills[0]
    else:
        state['wrong_streak'] = state.get('wrong_streak', 0) + 1
        state['correct_streak'] = 0

    # Return response to the frontend
    return {
        "question_id": question_id, # Include question_id in the response
        "correct": is_correct_overall,
        "transcribed_answer": user_answer_text, # Return the transcription that was evaluated
        "scores": scores,
        "next_skill": state.get('current_skill'),
        "level": state.get('level'),
        "streak": state.get('correct_streak'),
        "questions_asked": state.get('questions_asked', 0)
    }

# REMOVED: /answer_speech endpoint is no longer needed
# @app.post("/answer_speech")
# async def check_answer_speech(...):
#     pass

@app.get("/related")
async def get_related(skill: str = Query(...), question: str = Query(...), user: AuthenticatedUser = Depends(get_current_user)):
    results = collection.query(
        query_texts=[question],
        n_results=3,
        where={"skill": skill}
    )
    return {"related": results['documents'][0] if results['documents'] else []}

@app.post("/upload_resume")
async def upload_resume(
    resume: UploadFile = File(...),
    user: AuthenticatedUser = Depends(get_current_user)
):
    filename = resume.filename.lower()
    try:
        if filename.endswith(".pdf"):
            text = extract_text_from_pdf(resume)
        elif filename.endswith(".docx"):
            text = extract_text_from_docx(resume)
        else:
            raise HTTPException(status_code=400, detail="Unsupported file format")

        skills = extract_skills(text)
        user_resumes[user.user_id] = {
            "filename": resume.filename,
            "skills": skills,
            "text": text
        }
        if user.user_id in user_state:
            user_state[user.user_id]["questions_asked"] = 0 

        return {"message": "Resume uploaded and skills extracted", "skills": skills}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing resume: {str(e)}")

class GoogleAuthRequest(SQLModel):
    token: str

@app.post("/auth/google")
async def google_login(data: GoogleAuthRequest):
    user = await verify_google_token(data.token)
    return {"token": user.user_id, "user": {"userId": user.user_id}}

# New WebSocket endpoint for real-time video/face detection
@app.websocket("/ws/video_feed/{user_id}")
async def websocket_video_feed(websocket: WebSocket, user_id: str, token: str = Query(...)):
    # Authenticate the user with the token
    try:
        auth_user = await verify_google_token(token)
        if auth_user.user_id != user_id:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="User ID mismatch")
    except HTTPException as e:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason=f"Authentication failed: {e.detail}")
        return

    await websocket.accept()
    active_websockets[user_id] = websocket
    print(f"WebSocket connected for user: {user_id}")

    try:
        while True:
            data = await websocket.receive_json()
            face_count = data.get("face_count")

            if face_count is not None:
                print(f"User {user_id}: Detected {face_count} face(s).")
                if face_count > 1:
                    print(f"Multiple faces detected for user {user_id}. Ending interview.")
                    await websocket.send_json({"action": "end_interview", "reason": "Multiple faces detected."})
                    await websocket.close(code=status.WS_1000_NORMAL_CLOSURE, reason="Multiple faces detected.")
                    break
            else:
                print(f"User {user_id}: Received data without 'face_count': {data}")

    except WebSocketDisconnect:
        print(f"WebSocket disconnected for user: {user_id}")
    except Exception as e:
        print(f"WebSocket error for user {user_id}: {e}")
    finally:
        if user_id in active_websockets:
            del active_websockets[user_id]

@app.post("/end_interview/{user_id}")
async def end_interview_programmatically(user_id: str, reason: str = Query("Interview terminated by system.")):
    if user_id in active_websockets:
        websocket = active_websockets[user_id]
        try:
            await websocket.send_json({"action": "end_interview", "reason": reason})
            await websocket.close(code=status.WS_1000_NORMAL_CLOSURE, reason=reason)
            del active_websockets[user_id]
            return {"message": f"Interview for user {user_id} ended successfully.", "reason": reason}
        except Exception as e:
            print(f"Error sending end_interview message to WebSocket for user {user_id}: {e}")
            raise HTTPException(status_code=500, detail="Failed to end interview gracefully.")
    else:
        raise HTTPException(status_code=404, detail=f"No active interview session found for user {user_id}.")