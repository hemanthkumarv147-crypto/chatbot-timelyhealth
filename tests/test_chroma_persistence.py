import gc
import tempfile
import unittest

import chromadb


class ChromaPersistenceTests(unittest.TestCase):
    def test_persisted_document_is_retrievable_with_vector_query(self):
        with tempfile.TemporaryDirectory() as directory:
            client = chromadb.PersistentClient(path=directory)
            collection = None
            try:
                collection = client.create_collection(
                    name="retrieval-regression",
                    metadata={"hnsw:space": "cosine"},
                )
                document = "Timely Health connects families with healthcare providers."
                embedding = [0.1, 0.2, 0.3]
                collection.add(
                    ids=["timely-health-overview"],
                    documents=[document],
                    embeddings=[embedding],
                    metadatas=[{"source_url": "https://timelyhealth.in/about"}],
                )

                result = collection.query(
                    query_embeddings=[embedding],
                    n_results=1,
                    include=["documents"],
                )

                self.assertEqual(result["ids"], [["timely-health-overview"]])
                self.assertEqual(result["documents"], [[document]])
            finally:
                del collection
                client._system.stop()
                del client
                gc.collect()
