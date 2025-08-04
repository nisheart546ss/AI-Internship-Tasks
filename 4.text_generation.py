"""
Task 4: Generative Text Model
-----------------------------
This script generates text using GPT-2 model from HuggingFace.
Input: User prompt
Output: Coherent paragraph(s) generated
"""

from transformers import pipeline, set_seed

def generate_text(prompt, max_length=100):
    """
    Generates text based on the given prompt using GPT-2.
    """
    generator = pipeline("text-generation", model="gpt2")
    set_seed(42)  # For reproducibility
    result = generator(prompt, max_length=max_length, num_return_sequences=1)
    return result[0]['generated_text']

if __name__ == "__main__":
    user_prompt = input("Enter a prompt: ")
    print("\nGenerated Text:\n", generate_text(user_prompt))
