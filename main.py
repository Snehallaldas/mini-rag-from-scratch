from retriever import Retriever
from generator import Generator

documents = [
    "Dogs are loyal animals and great companions.",
    "Cats are independent pets that love to sleep.",
    "The stock market fluctuates daily.",
    "Pizza is a popular Italian food.",
    "Machine learning models learn patterns from data."
]

retriever = Retriever(documents)
generator = Generator()

query = "Why are dogs considered good pets?"

retrieved_docs = retriever.retrieve(query, k=2)

answer = generator.generate(query, retrieved_docs)

print("\nRetrieved Context:")
for doc in retrieved_docs:
    print("-", doc)

print("\nGenerated Answer:")
print(answer)