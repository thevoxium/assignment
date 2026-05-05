#this is where the app is assembled
# we are creating the app here, adding all 
# routes, running the startup logic
# and also serving the frontend files
# when the backend is started, the main.py does 5 main things
# obvioulsy importing things
# creating a fastapi app object
# registering all the api route groups /api/
# and on startup, it begins warming a cache in the background
# if the frontend is mounted, it serves it. 
import asyncio # running background tasks, without blocking the main startup
import pathlib
from fastapi import FastAPI #obvio, importing the fastapi object
from fastapi.middleware.cors import CORSMiddleware 
# cors middleware is used to allow requests from other domains, it is basically a browser secutiry mechanicsm
from fastapi.staticfiles import StaticFiles

from app.api.chat import chat_orchestrator, router as chat_router
from app.api.documents import router as documents_router

# in fast api, the route files expose an api router object
# named router, and then this file plugs them together

app = FastAPI(title="Financial AI Associate", version="0.1.0")

# allow request from all domains, all methods, all custom headers
# note - this is not a good practive in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# this just tells fastapi to take all the endpoints in these router files 
# and plug them with /api prefix, eg url is /api/chat
app.include_router(chat_router, prefix="/api")
app.include_router(documents_router, prefix="/api")


# just a decorator that runs this function on startup
# it starts warming the sec cache in the background
# app cna start seving requests while the cache is getting build
@app.on_event("startup")
async def warm_sec_cache() -> None:
    asyncio.create_task(chat_orchestrator.warm_sec_cache())

# Serve frontend — must be mounted last so API routes take priority
FRONTEND_DIR = pathlib.Path(__file__).parent.parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
