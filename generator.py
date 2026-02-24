from transformers import pipeline

class Generator:
    def __init__(self):
        self.generator = pipeline(
            "text2text-generation",
            model="google/flan-t5-base"
        )

    def generate(self, query, context_docs):
        context = " ".join(context_docs)

        prompt = f"""
Use the context below to answer the question.
If the answer is not in the context, say "I don't know."

Context:
{context}

Question:
{query}

Answer:
"""

        output = self.generator(prompt, max_length=100)
        return output[0]["generated_text"]