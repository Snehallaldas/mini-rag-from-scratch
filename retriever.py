from sentence_transformers import SentenceTransformer
import torch
import torch.nn.functional as F

class Retriever:
    def __init__(self, documents):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.documents = documents
        self.doc_embeddings = self.model.encode(documents, convert_to_tensor=True)

    def retrieve(self, query, k=2):
        query_embedding = self.model.encode(query, convert_to_tensor=True)

        scores = F.cosine_similarity(
            query_embedding.unsqueeze(0),
            self.doc_embeddings,
            dim=1
        )

        top_k = torch.topk(scores, k=k)

        retrieved_docs = [self.documents[idx] for idx in top_k.indices]
        return retrieved_docs