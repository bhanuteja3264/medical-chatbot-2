"""
LlamaIndex Indexing Pipeline for MIMIC-IV-Ext-CEKG.

One-time pipeline that reads key MIMIC tables and builds ChromaDB-backed
vector indices.  Once built, agents query the indices at runtime via
:meth:`get_query_engine` which returns a hybrid (BM25 + vector) retriever.

Architecture
------------
* **ChromaDB PersistentClient** stores embeddings on disk so they
  survive restarts.
* Six separate collections isolate different semantic domains
  (events, activities, ICD codes, SNOMED, entities, CNM5 features).
* **HuggingFaceEmbedding** (``all-MiniLM-L6-v2``) runs locally — no
  API key required, <100 MB model.
* **Hybrid retrieval** fuses BM25 (keyword) and dense (vector) results
  via reciprocal rank fusion for best-of-both-worlds search.

Usage
-----
::

    # Quick test with 100 rows per table
    python -m data.indexer --sample 100

    # Full indexing (hours — run overnight)
    python -m data.indexer
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chromadb
import pandas as pd
import structlog
from llama_index.core import (
    Document,
    Settings,
    StorageContext,
    VectorStoreIndex,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.vector_stores.chroma import ChromaVectorStore

from data.config import CHROMA_DIR, LLAMA_DIR, TABLE_PATHS
from data.mimic_loader import MimicLoader

logger = structlog.get_logger(__name__)

# ──────────────────────────────────────────────────────────────────────
# Collection definitions
# ──────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class CollectionSpec:
    """Declarative specification for one ChromaDB collection."""
    name: str
    table: str
    text_cols: list[str]
    meta_cols: list[str]
    # Tables that should be streamed in chunks instead of loaded fully.
    stream: bool = False
    # If the table is split across multiple part-files, list them here.
    part_tables: list[str] = field(default_factory=list)


COLLECTIONS: list[CollectionSpec] = [
    CollectionSpec(
        name="mimic_eventlog",
        table="EventLog",
        text_cols=["Activity", "Activity_Synonym"],
        meta_cols=[
            "Event_ID",
            "Timestamp",
            "Entity1_ID",
            "Entity2_ID",
            "Activity_Instance_ID",
        ],
        stream=True,
    ),
    CollectionSpec(
        name="mimic_activity_attrs",
        table="ActivityAttributes",
        text_cols=["Activity", "Activity_Attribute", "Activity_Attribute_Value"],
        meta_cols=["Activity_Attributes_ID", "Activity_Synonym"],
        stream=True,   # ~190 M rows
    ),
    CollectionSpec(
        name="mimic_icd",
        table="ICD",
        text_cols=["ICD_Code_Title"],
        meta_cols=["ICD_Code", "ICD_Version"],
    ),
    CollectionSpec(
        name="mimic_snomed",
        table="SCT_Node",
        text_cols=["SCT_DescriptionA_Type2", "SCT_DescriptionB"],
        meta_cols=["SCT_ID", "SCT_Code", "SCT_Semantic_Tags", "SCT_Type"],
    ),
    CollectionSpec(
        name="mimic_entities",
        table="EntitiesAttributes",
        text_cols=["Name", "Value"],
        meta_cols=["Origin", "ID", "Category"],
        stream=True,
    ),
    CollectionSpec(
        name="mimic_cnm5_features",
        table="CNM5_with_features_part1",
        text_cols=["Activity", "Activity_Attribute", "Activity_Attribute_Value"],
        meta_cols=["Activity_Instance_ID", "Activity_Synonym"],
        stream=True,
        part_tables=[
            "CNM5_with_features_part1",
            "CNM5_with_features_part2",
            "CNM5_with_features_part3",
            "CNM5_with_features_part4",
        ],
    ),
]


# ──────────────────────────────────────────────────────────────────────
# MimicIndexer
# ──────────────────────────────────────────────────────────────────────

class MimicIndexer:
    """Build and query ChromaDB vector indices for MIMIC-IV-Ext-CEKG tables."""

    _embed_ready: bool = False  # class-level flag for one-time setup

    def __init__(self) -> None:
        # Ensure output directories exist.
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        LLAMA_DIR.mkdir(parents=True, exist_ok=True)

        self.loader = MimicLoader()
        self.chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))

        # NOTE: embedding model is loaded lazily on first use via
        # _ensure_embed_model() to avoid blocking the async event loop.

        logger.info(
            "indexer_init",
            chroma_dir=str(CHROMA_DIR),
            llama_dir=str(LLAMA_DIR),
        )

    # -- Lazy embedding model setup -----------------------------------
    @classmethod
    def _ensure_embed_model(cls) -> None:
        """Load the embedding model and node parser once (thread-safe)."""
        if cls._embed_ready:
            return
        logger.info("embed_model_loading")
        Settings.embed_model = HuggingFaceEmbedding(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
        )
        Settings.node_parser = SentenceSplitter(
            chunk_size=512,
            chunk_overlap=50,
        )
        cls._embed_ready = True
        logger.info("embed_model_ready")

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def build_all(self, *, sample_n: int | None = None) -> None:
        """Build all 6 collections.

        Parameters
        ----------
        sample_n:
            If provided, only index the first *sample_n* rows per table.
            Useful for quick smoke-tests.
        """
        self._ensure_embed_model()
        t0 = time.perf_counter()
        for spec in COLLECTIONS:
            self._build_collection(spec, sample_n=sample_n)
        elapsed = round(time.perf_counter() - t0, 1)
        logger.info("build_all_done", elapsed_s=elapsed)

    def get_query_engine(
        self,
        collection: str,
        *,
        similarity_top_k: int = 5,
        bm25_top_k: int = 5,
    ) -> QueryFusionRetriever:
        """Return a hybrid retriever (BM25 + vector) for *collection*.

        Parameters
        ----------
        collection:
            One of the six collection names (e.g. ``'mimic_icd'``).
        similarity_top_k:
            Number of results from the vector retriever.
        bm25_top_k:
            Number of results from BM25.

        Returns
        -------
        QueryFusionRetriever
            A retriever that fuses BM25 and vector results using
            reciprocal rank fusion.
        """
        self._ensure_embed_model()
        persist_dir = LLAMA_DIR / collection
        if not persist_dir.exists():
            raise FileNotFoundError(
                f"Index for '{collection}' not found at {persist_dir}. "
                "Run `python -m data.indexer` first."
            )

        # Recreate the ChromaDB-backed vector store index.
        chroma_coll = self.chroma_client.get_or_create_collection(collection)
        vector_store = ChromaVectorStore(chroma_collection=chroma_coll)
        storage_ctx = StorageContext.from_defaults(
            vector_store=vector_store,
            persist_dir=str(persist_dir),
        )
        index = VectorStoreIndex.from_vector_store(
            vector_store,
            storage_context=storage_ctx,
        )

        # Build sub-retrievers.
        vector_retriever = index.as_retriever(similarity_top_k=similarity_top_k)

        # BM25 needs the full docstore.
        try:
            bm25_retriever = BM25Retriever.from_defaults(
                docstore=index.docstore,
                similarity_top_k=bm25_top_k,
            )
        except Exception:
            # Fallback: if docstore is empty/unavailable, skip BM25.
            logger.warning(
                "bm25_fallback",
                collection=collection,
                reason="docstore not populated — using vector-only",
            )
            return vector_retriever  # type: ignore[return-value]

        # Fuse with reciprocal rank fusion.
        fusion_retriever = QueryFusionRetriever(
            retrievers=[vector_retriever, bm25_retriever],
            retriever_weights=[0.6, 0.4],
            similarity_top_k=similarity_top_k,
            num_queries=1,  # no query augmentation
            mode="reciprocal_rerank",
        )
        logger.info("query_engine_ready", collection=collection)
        return fusion_retriever

    def list_collections(self) -> list[str]:
        """Return names of all collections that have been indexed."""
        collections = self.chroma_client.list_collections()
        return [c.name if hasattr(c, "name") else str(c) for c in collections]

    # ------------------------------------------------------------------ #
    # Internal: collection builder
    # ------------------------------------------------------------------ #
    def _build_collection(
        self,
        spec: CollectionSpec,
        *,
        sample_n: int | None = None,
    ) -> None:
        """Index a single collection from its ``CollectionSpec``."""
        logger.info(
            "build_collection_start",
            collection=spec.name,
            table=spec.table,
            sample_n=sample_n,
        )
        t0 = time.perf_counter()

        # Collect Documents from the table(s).
        documents = self._table_to_documents(spec, sample_n=sample_n)
        if not documents:
            logger.warning(
                "build_collection_empty", collection=spec.name,
            )
            return

        # Create / replace ChromaDB collection.
        try:
            self.chroma_client.delete_collection(spec.name)
        except Exception:
            pass  # collection didn't exist yet
        chroma_coll = self.chroma_client.get_or_create_collection(spec.name)
        vector_store = ChromaVectorStore(chroma_collection=chroma_coll)

        storage_ctx = StorageContext.from_defaults(vector_store=vector_store)

        # Build the VectorStoreIndex (this embeds all documents).
        index = VectorStoreIndex.from_documents(
            documents,
            storage_context=storage_ctx,
            show_progress=True,
        )

        # Persist LlamaIndex metadata alongside the ChromaDB store.
        persist_dir = LLAMA_DIR / spec.name
        persist_dir.mkdir(parents=True, exist_ok=True)
        index.storage_context.persist(persist_dir=str(persist_dir))

        elapsed = round(time.perf_counter() - t0, 1)
        logger.info(
            "build_collection_done",
            collection=spec.name,
            documents=len(documents),
            elapsed_s=elapsed,
        )

    # ------------------------------------------------------------------ #
    # Internal: DataFrame → LlamaIndex Documents
    # ------------------------------------------------------------------ #
    def _table_to_documents(
        self,
        spec: CollectionSpec,
        *,
        sample_n: int | None = None,
    ) -> list[Document]:
        """Convert table rows into LlamaIndex ``Document`` objects."""
        documents: list[Document] = []
        rows_seen = 0

        tables = spec.part_tables if spec.part_tables else [spec.table]

        for table_name in tables:
            if sample_n is not None and rows_seen >= sample_n:
                break

            if spec.stream:
                docs = self._stream_to_docs(
                    table_name, spec, sample_n=sample_n, offset=rows_seen,
                )
            else:
                docs = self._load_to_docs(
                    table_name, spec, sample_n=sample_n,
                )

            documents.extend(docs)
            rows_seen += len(docs)

        return documents

    def _load_to_docs(
        self,
        table_name: str,
        spec: CollectionSpec,
        *,
        sample_n: int | None = None,
    ) -> list[Document]:
        """Load full table and convert to Documents."""
        df = self.loader.load(table_name)
        if sample_n is not None:
            df = df.head(sample_n)
        return self._df_to_docs(df, spec)

    def _stream_to_docs(
        self,
        table_name: str,
        spec: CollectionSpec,
        *,
        sample_n: int | None = None,
        offset: int = 0,
    ) -> list[Document]:
        """Stream table in chunks and convert to Documents."""
        documents: list[Document] = []
        remaining = (sample_n - offset) if sample_n is not None else None

        for chunk in self.loader.stream(table_name, chunksize=50_000):
            if remaining is not None:
                chunk = chunk.head(remaining)

            docs = self._df_to_docs(chunk, spec)
            documents.extend(docs)

            if remaining is not None:
                remaining -= len(docs)
                if remaining <= 0:
                    break

        return documents

    @staticmethod
    def _df_to_docs(
        df: pd.DataFrame,
        spec: CollectionSpec,
    ) -> list[Document]:
        """Convert a DataFrame (or chunk) into ``Document`` objects.

        *text* is the concatenation of ``spec.text_cols`` values.
        *metadata* is a dict of ``spec.meta_cols`` values.
        """
        docs: list[Document] = []
        # Only keep columns that actually exist in the DataFrame.
        text_cols = [c for c in spec.text_cols if c in df.columns]
        meta_cols = [c for c in spec.meta_cols if c in df.columns]

        for _, row in df.iterrows():
            # Build text — join non-null text columns with a separator.
            text_parts = [
                str(row[c]) for c in text_cols
                if pd.notna(row[c]) and str(row[c]).strip()
            ]
            text = " | ".join(text_parts)
            if not text:
                continue  # skip empty-text rows

            # Build metadata — convert to JSON-safe Python scalars.
            metadata: dict[str, Any] = {}
            for c in meta_cols:
                val = row[c]
                if pd.isna(val):
                    metadata[c] = None
                elif isinstance(val, (int, float, str, bool)):
                    metadata[c] = val
                else:
                    metadata[c] = str(val)

            docs.append(Document(text=text, metadata=metadata))

        return docs


# ──────────────────────────────────────────────────────────────────────
# CLI entry-point
# ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build MIMIC-IV vector indices (ChromaDB + LlamaIndex)",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Only index first N rows per table (for quick testing)",
    )
    parser.add_argument(
        "--collection",
        type=str,
        default=None,
        help="Build a single collection by name (e.g. mimic_icd)",
    )
    args = parser.parse_args()

    indexer = MimicIndexer()

    if args.collection:
        # Build one specific collection.
        spec = next(
            (s for s in COLLECTIONS if s.name == args.collection), None
        )
        if spec is None:
            avail = [s.name for s in COLLECTIONS]
            print(f"Unknown collection '{args.collection}'. Available: {avail}")
            return
        indexer._build_collection(spec, sample_n=args.sample)
    else:
        indexer.build_all(sample_n=args.sample)

    print("\nIndexed collections:")
    for name in indexer.list_collections():
        print(f"  - {name}")
    print(f"\nChromaDB dir: {CHROMA_DIR}")
    print(f"LlamaIndex dir: {LLAMA_DIR}")


if __name__ == "__main__":
    main()
