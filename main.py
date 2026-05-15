from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sentence_transformers import SentenceTransformer
import faiss


app = FastAPI()

# CORS (frontend connect important)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# AI Model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Logs
logs = [
    "database connection error",
    "server crashed due to memory",
    "login failed issue",
    "api timeout error"
]

# FAISS index
embeddings = model.encode(logs)
dimension = len(embeddings[0])
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# Search
def search_log(query):
    q_embed = model.encode([query])
    D, I = index.search(q_embed, k=2)
    return [logs[i] for i in I[0]]

# Home
@app.get("/")
def home():
    return {"status": "backend working"}

# Analyze API
@app.get("/analyze")
def analyze(log: str):
    result = search_log(log)

    return {
        "input": log,
        "similar_logs": result,
        "reason": "AI matched similar logs",
        "solution": "Check system logs and restart service"
    }