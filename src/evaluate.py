def calculate_exact_match(prediction, ground_truth):
    """
    Compares the LLM prediction to the true label.
    Returns 1.0 for a match, 0.0 otherwise.
    """
    is_match=prediction.strip().lower()==ground_truth.strip().lower()
    return 1.0 if is_match else 0.0
