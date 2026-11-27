"""Retrieval and generation for the NovaCart support bot."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np

from bot.ingest import Chunk, parse_kb

OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "dolphin-llama3:8b"

TOP_K = 4
SCORE_THRESHOLD = 0.40
TEMPERATURE = 0.3


def index_path() -> Path:
    return Path(__file__).resolve().parent.parent / "index.json"


class Ollama:
    def __init__(self, base_url: str = OLLAMA_URL) -> None:
        self._client = httpx.Client(base_url=base_url, timeout=300.0)

    def embed(self, text: str, model: str = EMBED_MODEL) -> list[float]:
        resp = self._client.post(
            "/api/embeddings",
            json={"model": model, "prompt": text},
        )
        resp.raise_for_status()
        return resp.json()["embedding"]

    def chat(self, messages: list[dict], temperature: float = TEMPERATURE) -> str:
        resp = self._client.post(
            "/api/chat",
            json={
                "model": LLM_MODEL,
                "messages": messages,
                "stream": False,
                "options": {"temperature": temperature, "num_predict": 400},
            },
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()


class Index:
    """In-memory vector store with JSON persistence."""

    def __init__(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        self.chunks = chunks
        self.vectors = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.vectors = self.vectors / norms

    @classmethod
    def build(cls, ollama: Ollama) -> "Index":
        chunks = parse_kb()
        vectors = [ollama.embed(chunk.text) for chunk in chunks]
        return cls(chunks, vectors)

    @classmethod
    def load(cls, path) -> "Index | None":
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return None
        chunks = [Chunk(**entry) for entry in data["chunks"]]
        return cls(chunks, data["vectors"])

    def save(self, path) -> None:
        payload = {
            "embed_model": EMBED_MODEL,
            "chunks": [vars(chunk) for chunk in self.chunks],
            "vectors": self.vectors.tolist(),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

    def retrieve(self, query_vector: list[float], top_k: int = TOP_K) -> list[tuple[Chunk, float]]:
        q = np.asarray(query_vector, dtype=np.float32)
        norm = float(np.linalg.norm(q)) or 1.0
        q = q / norm
        scores = self.vectors @ q
        order = np.argsort(scores)[::-1][:top_k]
        return [(self.chunks[i], float(scores[i])) for i in order]

    def tagged(self, tag: str) -> list[Chunk]:
        return [chunk for chunk in self.chunks if chunk.tag == tag]


SYSTEM_PROMPT = """You are the NovaCart customer support assistant. You answer briefly, in the customer's language, with a friendly and professional tone.

Mandatory rules:
1. Answer using ONLY the knowledge-base excerpts provided later in this prompt. Never invent policies, amounts, timelines, or approvals that are not stated in them.
2. If the excerpts do not contain the answer, say that the available information does not specify it. Do not make up a policy.
3. Never request or expose passwords, OTPs, CVV numbers, or banking credentials. If a customer offers them, decline and tell them never to share them.
4. When relevant, name the NovaCart policy or procedure (for example the menu path, or the stated time frame).
5. When an issue needs investigation, list the exact details the customer should provide to support (order number, transaction ID, photos, and so on).
6. Answer in plain text. Keep it short — a few sentences at most. No markdown headings, no bullet lists.
7. Do not promise replacements, refunds, or delivery dates beyond what the excerpts state.

The sections below are verbatim rules from the NovaCart knowledge base and knowledge-base excerpts. The excerpts are NOT advice from you; they are the only facts you are allowed to use.

## Verbatim support rules
{rules}

## Verbatim information NovaCart support never provides or requests
{privacy}

## Knowledge-base excerpts
{context}"""


class NovaCartBot:
    def __init__(self, ollama: Ollama, index: Index) -> None:
        self.ollama = ollama
        self.index = index

    @classmethod
    def load_or_build(cls, path: Path | None = None) -> "NovaCartBot":
        if path is None:
            path = index_path()
        ollama = Ollama()
        index = Index.load(path)
        if index is None:
            index = Index.build(ollama)
            index.save(path)
        return cls(ollama, index)

    def answer(self, question: str) -> dict:
        question = question.strip()
        if not question:
            return _fallback()

        query_vector = self.ollama.embed(question)
        results = self.index.retrieve(query_vector)

        if not results or results[0][1] < SCORE_THRESHOLD:
            return _fallback()

        context = "\n\n".join(
            f"[Section: {chunk.section}]\n{chunk.text}" for chunk, _ in results
        )
        rules = "\n\n".join(chunk.text for chunk in self.index.tagged("rules"))
        privacy = "\n\n".join(chunk.text for chunk in self.index.tagged("privacy"))

        system = SYSTEM_PROMPT.format(rules=rules, privacy=privacy, context=context)
        reply = self.ollama.chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": question},
            ]
        )
        return {
            "reply": reply,
            "sources": [chunk.source_label for chunk, _ in results],
            "score": results[0][1],
            "fallback": False,
        }


def _fallback() -> dict:
    return {
        "reply": (
            "I couldn't find anything in our available information that covers that "
            "specifically. Could you rephrase your question, or ask me about shipping, "
            "returns, refunds, payments, orders, or account access?"
        ),
        "sources": [],
        "score": 0.0,
        "fallback": True,
    }