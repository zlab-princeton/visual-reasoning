def build_visualpuzzles_prompt_template(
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
        "You are given a visual reasoning question based on the given image.\n" 
        "Your final answer should be one of the options in the image.\n" 
        f"Question: {question}\n"
    )