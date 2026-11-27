"""Build (or rebuild) the vector index and persist it to index.json."""

from bot.rag import Index, Ollama, index_path


def main() -> None:
    ollama = Ollama()
    index = Index.build(ollama)
    index.save(index_path())
    print(f"Indexed {len(index.chunks)} chunks -> {index_path()}")


if __name__ == "__main__":
    main()