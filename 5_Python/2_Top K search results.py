"""
A RAG retriever streams candidate documents as (document_id, score) pairs.
The stream is too large to load into memory.
Write top_k_documents(results, k) to return the best k pairs.

1- Return results from highest to lowest score. If scores tie, the document that arrived first ranks higher.
2- If fewer than k results arrive, return all of them in ranked order. If k <= 0, return [] without consuming the input.
3- Process the input in one pass and use O(k) extra memory for positive k.
"""

# heapq module implements a min-heap, which is a data structure that always keeps the minimum element at index 0.
# heapq is not necessarily a fully sorted list. It only guarantees that the smallest element is at the root, index 0.
import heapq

def top_k_documents(results, k) -> list[tuple]:

    if k <= 0:
        return []

    top_k = []

    for i, (doc_id, score) in enumerate(results):

        entry = (score, -i, doc_id)

        if len(top_k) < k:
            heapq.heappush(top_k, entry) # Inserts an element while maintaining the heap structure (i.e., the minimum element at index 0).

        elif entry > top_k[0]: # Python compares tuples' elements from left to right. If the first elements are equal, it compares second elements.
            heapq.heapreplace(top_k, entry) # Removes the minimum element and inserts a new element.

    return [(doc_id, score) for score, _, doc_id in sorted(top_k, reverse=True)]