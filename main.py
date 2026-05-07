from fastapi import FastAPI
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

app = FastAPI()

# Lightweight embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


def check_relevance(current_desc, prior_desc):
    current_desc = current_desc.lower()
    prior_desc = prior_desc.lower()

    current_embedding = model.encode([current_desc])
    prior_embedding = model.encode([prior_desc])

    similarity = cosine_similarity(
        current_embedding,
        prior_embedding
    )[0][0]

    current_words = set(current_desc.split())
    prior_words = set(prior_desc.split())

    overlap = len(current_words.intersection(prior_words))

    # Combined heuristic
    if similarity > 0.55:
        return True

    if overlap >= 2:
        return True

    return False


@app.post("/predict")
async def predict(payload: dict):

    predictions = []

    cases = payload.get("cases", [])

    for case in cases:

        case_id = case.get("case_id")

        current_study = case.get("current_study", {})
        current_desc = current_study.get(
            "study_description",
            ""
        )

        prior_studies = case.get("prior_studies", [])

        for prior in prior_studies:

            prior_id = prior.get("study_id")
            prior_desc = prior.get(
                "study_description",
                ""
            )

            result = check_relevance(
                current_desc,
                prior_desc
            )

            predictions.append({
                "case_id": case_id,
                "study_id": prior_id,
                "predicted_is_relevant": result
            })

    return {
        "predictions": predictions
    }