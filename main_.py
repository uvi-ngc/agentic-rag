from transformers import pipeline
import torch
import fitz
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np


def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text


def chunk_text(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def search(query, k=1):
    query_vec = model.encode([query])
    distances, indices = index.search(query_vec, k)
    return [chunks[i] for i in indices[0]]


model = SentenceTransformer("all-MiniLM-L6-v2")

chunks = chunk_text(extract_text_from_pdf("./data_pdf/vw-id4-2020.pdf"))
embeddings = model.encode(chunks)

dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)

index.add(np.array(embeddings))

# results = search("how to adjust steering wheel?")
# for r in results:
#     print("*" * 100)
#     print(r)

model_name = "google/gemma-4-E4B-it"
pipe = pipeline(
    "image-text-to-text", model=model_name, device="cpu", dtype=torch.bfloat16
)


def requeryInference(query: str) -> str:
    message = [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": "You are a proofreader, your only task is to correct user query for spelling correction and semantic correction in context of automotive related topics. and if and only if necessary then rephrase the query. you do not react to anything else.",
                }
            ],
        },
        {
            "role": "user",
            "content": [{"type": "text", "text": "{}".format(query)}],
        },
    ]
    output = pipe(text=message)
    return output[0]["generated_text"][-1]["content"]


def structuredInference(query: str) -> str:
    message = [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": "You are a digital car assistant and a mechanic, your input will always be a similiar search ouput from a vector database. your task is to analyze the user input and similar search result, and try to find the answer to user query, articulate your answer in a structured manner so user can understand.",
                }
            ],
        },
        {
            "role": "user",
            "content": [{"type": "text", "text": "{}".format(query)}],
        },
    ]
    output = pipe(text=message)
    return output[0]["generated_text"][-1]["content"]


def agenticPipeline(query):
    refined_query = requeryInference(query=query)
    print("=" * 50, "Refined Query", "=" * 50)
    print(refined_query)
    print("*" * (100 + len("Refined Query")))
    similar_sarch = " ".join(search(refined_query, k=3))
    print("=" * 50, "similar_search", "=" * 50)
    print(similar_sarch)
    print("*" * (100 + len("similar_search")))
    output = structuredInference(similar_sarch)
    print("=" * 50, "output", "=" * 50)
    print(output)
    print("*" * (100 + len("output")))


agenticPipeline("how to disable front assist?")
