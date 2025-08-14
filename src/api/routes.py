from fastapi import APIRouter
from pydantic import BaseModel
from ..online_features import recommend_for_user
from .schemas import RecommendUserRequest

router = APIRouter()

@router.post("/recommendations_user")
async def recommendations_user(req: RecommendUserRequest):
    recs = recommend_for_user(req.user_id, top_k=req.top_k or 10, candidate_limit=req.candidate_limit or 200)
    return {"recommendations": recs}
