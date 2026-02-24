import logging
from app.config import GROQ_API_KEY
import groq

logger = logging.getLogger("skinsight")

api_key = GROQ_API_KEY

client = groq.Client(api_key=api_key)


def get_advisory(prediction: str, confidence: float, lesion_type: str | None = None) -> str:
    """
    Generate a clinical advisory using the Groq API for a given skin lesion prediction.

    Args:
        prediction (str): 'Benign' or 'Malignant'
        confidence (float): Confidence score (0-1)
        lesion_type (str | None): Specific malignant lesion type if applicable

    Returns:
        str: Advisory text
    """
    prompt = f"""
    You are a highly reliable dermatology-assistant AI. A skin lesion image was analyzed by a model.

    Results:
    - Prediction: {prediction}
    - Confidence: {confidence:.2f}
    {f"- Suspected cancer type: {lesion_type}" if lesion_type else ""}

    Write a plain-text advisory only. Do NOT use stars, bullets, markdown, or special symbols. 
    Use short, clear sentences.

    Rules:
    If benign:
    - Explain that it is low-risk.
    - Advise routine monitoring.
    - Recommend sun protection.
    - Suggest when the next follow-up should be.

    If malignant:
    - State that the finding is concerning.
    - Recommend urgent consultation with a dermatologist or oncologist.
    - Explain the next medical steps (biopsy, examination).
    - Mention that early action improves outcomes.

    Output must be 4–6 short lines, simple, clinical, and direct.
    Never include a disclaimer, never say “AI model,” and never use any list bullets.
    """

    try:
        response = client.chat.completions.create(
            model="Llama-3.3-70B-Versatile",
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content.strip()
    
    except Exception as e:
        logger.error("Advisory generation failed; using fallback", exc_info=e)
        return (
            "Based on the analysis, a medical professional should review this lesion. "
            "Please consider consulting a dermatologist for confirmation."
        )