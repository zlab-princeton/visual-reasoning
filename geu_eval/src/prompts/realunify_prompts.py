from typing import List

def build_realunify_prompt_template(question: str, option: list) -> str:
    """
    Build the full prompt string for a given question type.

    Args:
        question: The question to be answered.
        options: The answer options for the question.
    Returns:
        The full prompt string to be fed into the model.
    """
    if len(option) == 0:
        return (
            "You are given a visual reasoning question based on the given image.\n"
            f"Question: {question}\n"
        )
    return (
        "You are given a visual reasoning question based on the given image.\n"  
        "Your final answer should be one of the options.\n"
        f"Question: {question}\n"
        f"Options: {option}\n"
    )