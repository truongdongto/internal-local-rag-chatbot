"""Chatbot Pipeline Package.

Exports are resolved lazily so that importing a light submodule (e.g.
``pipeline.sparse`` or ``pipeline.llm_providers``) does not load torch,
Docling and the embedding models.
"""

from importlib import import_module

__version__ = "2.0.0"

_EXPORTS = {
    "ChatbotPipeline": "pipeline.orchestrator",
    "QueryOptimizer": "pipeline.retrieval",
    "HybridRetriever": "pipeline.retrieval",
    "Reranker": "pipeline.retrieval",
    "ContextBuilder": "pipeline.retrieval",
    "LLMGenerator": "pipeline.llm_generation",
    "PromptConstructor": "pipeline.llm_generation",
    "InputGuardrails": "pipeline.guardrails",
    "OutputGuardrails": "pipeline.guardrails",
    "ResponseEvaluator": "pipeline.guardrails",
    "QdrantStore": "pipeline.storage",
    "EmbeddingService": "pipeline.embeddings",
    "DocumentChunker": "pipeline.chunking",
    "IngestionService": "pipeline.ingestion.service",
    "FeedbackStore": "pipeline.feedback",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(import_module(_EXPORTS[name]), name)
    raise AttributeError(f"module 'pipeline' has no attribute {name!r}")
