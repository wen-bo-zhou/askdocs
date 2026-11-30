"""HTTP API package. All routes are mounted under ``/api/v1``."""

from fastapi import APIRouter

from askdocs.api import auth, conversations, documents, knowledge_bases, search, workspaces

api_router = APIRouter()
api_router.include_router(auth.router)
api_router.include_router(workspaces.router)
api_router.include_router(knowledge_bases.router)
api_router.include_router(documents.router)
api_router.include_router(search.router)
api_router.include_router(conversations.router)

__all__ = ["api_router"]
