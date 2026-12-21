"""
A RAG pipeline receives document chunks from a generator.
Some chunks arrive twice because an ingestion job retried.
You want to send each chunk to the embedding API only once.

Write unique_chunks(chunks) as a generator.
Each input chunk is a dictionary with an "id" and "text".
Yield the first chunk for each ID, preserve the original order, and process the input in one pass without loading all the chunks into memory.
"""
from collections.abc import Iterator

def unique_chunks(chunks) -> Iterator[dict]:

    # A Python set uses a hash table, which makes membership checking significantly faster than searching a list. Complexity: O(1).
    chunk_ids = set()

    for chunk in chunks:
        if chunk["id"] not in chunk_ids:
            chunk_ids.add(chunk["id"])

            # Generator function and lazy evaluation
            yield chunk

