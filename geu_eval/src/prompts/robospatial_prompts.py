from typing import List

def build_robospatial_prompt_template(
    question: str,
) -> str:
    """
    Build the full prompt string for a given question type.

    Args:
        question: The question to be answered.

    Returns:
        The full prompt string to be fed into the model.
    """
    return (
        "You are given a spatial understanding question based on the given image.\n"  
        f"Question: {question}\n"
    )