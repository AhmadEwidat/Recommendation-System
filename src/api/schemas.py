from pydantic import BaseModel

class RecommendUserRequest(BaseModel):
    user_id: int
    top_k: int | None = 10
    candidate_limit: int | None = 200
