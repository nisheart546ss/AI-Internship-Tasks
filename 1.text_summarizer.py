"""
Task 1: Text Summarization Tool
--------------------------------
This script summarizes lengthy text using HuggingFace Transformers.
Input: A long article or paragraph.
Output: Concise summarized text.
"""

from transformers import pipeline

def summarize_text(text):
    """
    Summarizes the given text using a pre-trained summarization model.
    """
    try:
        summarizer = pipeline("summarization")
        summary = summarizer(text, max_length=100, min_length=30, do_sample=False)
        return summary[0]['summary_text']
    except Exception as e:
        return f"Error: {e}"

if __name__ == "__main__":
    # Example input text (replace with user input or file input)
    article = """
    Artificial Intelligence (AI) is revolutionizing industries globally. It improves
    efficiency, reduces costs, and enhances decision-making in various fields such
    as healthcare, finance, and transportation. AI models can analyze vast datasets,
    detect patterns, and predict outcomes with remarkable accuracy.
    """

    print("Original Article:\n", article)
    print("\nSummarized Article:\n", summarize_text(article))
