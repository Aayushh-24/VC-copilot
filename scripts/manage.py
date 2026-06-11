#!/usr/bin/env python3
"""
VC Copilot – CLI Management Script
Usage:
    python scripts/manage.py seed          # Seed vector store from dataset
    python scripts/manage.py prep-finetune  # Prepare fine-tuning dataset
    python scripts/manage.py finetune       # Run LoRA fine-tuning
    python scripts/manage.py benchmark      # Run evaluation benchmark
    python scripts/manage.py stats          # Show system stats
"""

import sys
import os
import json
import argparse
import logging

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def cmd_seed(args):
    """Seed vector store and knowledge graph from the VC dataset."""
    from backend.pipeline.vector_store import VectorStore
    from backend.graph.knowledge_graph import KnowledgeGraphStore, EntityExtractor
    from backend.utils.config import settings

    dataset_path = args.dataset or "./data/raw/vc_dataset.json"

    logger.info(f"Seeding from {dataset_path}...")

    vs = VectorStore(
        persist_dir=settings.CHROMA_PERSIST_DIR,
        collection_name=settings.CHROMA_COLLECTION_NAME,
        embedding_model=settings.EMBEDDING_MODEL,
    )
    chunks_added = vs.load_dataset(dataset_path)
    logger.info(f"✅ Vector store: {chunks_added} chunks indexed")

    kg = KnowledgeGraphStore()
    extractor = EntityExtractor()

    with open(dataset_path) as f:
        dataset = json.load(f)

    for doc in dataset:
        extraction = extractor.extract_from_dataset(doc)
        result = kg.store_extraction(extraction)
        logger.info(f"  → {doc['company']}: {result['entities']} entities, {result['relationships']} relationships")

    stats = vs.get_stats()
    kg_stats = kg.get_graph_stats()
    logger.info(f"\n📊 Final Stats:")
    logger.info(f"  Vector store: {stats['total_chunks']} chunks, {stats['documents']} documents")
    logger.info(f"  Knowledge graph: {kg_stats.get('total_entities', 0)} entities")


def cmd_prep_finetune(args):
    """Prepare fine-tuning dataset from VC Q&A pairs."""
    from models.finetune import prepare_finetuning_dataset

    dataset_path = args.dataset or "./data/raw/vc_dataset.json"
    output_path = args.output or "./data/processed/training_data.json"

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    count = prepare_finetuning_dataset(dataset_path, output_path)
    logger.info(f"✅ Prepared {count} training samples → {output_path}")


def cmd_finetune(args):
    """Run LoRA/QLoRA fine-tuning."""
    from models.finetune import run_lora_finetuning
    from backend.utils.config import settings

    logger.info("Starting LoRA fine-tuning...")
    result = run_lora_finetuning(
        base_model=args.model or settings.HF_MODEL_NAME,
        dataset_path=args.dataset or "./data/processed/training_data.json",
        output_dir=args.output or settings.FINETUNED_MODEL_PATH,
        num_epochs=args.epochs or settings.FINETUNE_EPOCHS,
        batch_size=args.batch_size or settings.FINETUNE_BATCH_SIZE,
        lora_rank=settings.LORA_RANK,
        use_4bit=not args.no_quantize,
    )
    logger.info(f"✅ Fine-tuning complete: {result}")


def cmd_benchmark(args):
    """Run evaluation benchmark."""
    from backend.pipeline.vector_store import VectorStore
    from backend.pipeline.rag_pipeline import RAGPipeline
    from backend.evaluation.evaluator import RAGEvaluationFramework
    from backend.utils.config import settings

    vs = VectorStore(
        persist_dir=settings.CHROMA_PERSIST_DIR,
        collection_name=settings.CHROMA_COLLECTION_NAME,
    )
    pipeline = RAGPipeline(vector_store=vs)
    evaluator = RAGEvaluationFramework()

    dataset_path = args.dataset or "./data/raw/vc_dataset.json"
    test_cases = evaluator.load_test_cases_from_dataset(dataset_path)
    limit = args.limit or 10

    logger.info(f"Running benchmark on {min(limit, len(test_cases))} test cases...")
    result = evaluator.benchmark(
        test_cases=test_cases[:limit],
        rag_pipeline=pipeline,
        threshold=args.threshold or 0.6,
    )

    logger.info("\n📊 Benchmark Results:")
    logger.info(f"  Total queries: {result.total_queries}")
    logger.info(f"  Pass rate: {result.pass_rate*100:.1f}% (threshold: {result.threshold})")
    logger.info(f"  Avg overall score: {result.avg_overall_score:.4f}")
    logger.info(f"  Avg answer relevance: {result.avg_answer_relevance:.4f}")
    logger.info(f"  Avg faithfulness: {result.avg_faithfulness:.4f}")
    logger.info(f"  Avg context precision: {result.avg_context_precision:.4f}")


def cmd_stats(args):
    """Show system statistics."""
    from backend.pipeline.vector_store import VectorStore
    from backend.graph.knowledge_graph import KnowledgeGraphStore
    from backend.utils.config import settings

    vs = VectorStore(persist_dir=settings.CHROMA_PERSIST_DIR)
    vs_stats = vs.get_stats()

    kg = KnowledgeGraphStore()
    kg_stats = kg.get_graph_stats()

    logger.info("\n📊 VC Copilot System Stats")
    logger.info("─" * 40)
    logger.info(f"Vector Store:")
    logger.info(f"  Collection: {vs_stats['collection_name']}")
    logger.info(f"  Total chunks: {vs_stats['total_chunks']}")
    logger.info(f"  Documents: {vs_stats['documents']}")
    logger.info(f"  Embedding model: {vs_stats['embedding_model']}")
    logger.info(f"\nKnowledge Graph:")
    logger.info(f"  Storage: {kg_stats.get('storage', 'unknown')}")
    logger.info(f"  Total entities: {kg_stats.get('total_entities', 0)}")
    logger.info(f"  Total relationships: {kg_stats.get('total_relationships', 0)}")

    if kg_stats.get("entity_types"):
        for t, c in kg_stats["entity_types"].items():
            logger.info(f"    {t}: {c}")


def main():
    parser = argparse.ArgumentParser(description="VC Copilot CLI")
    subparsers = parser.add_subparsers(dest="command")

    # seed
    p_seed = subparsers.add_parser("seed", help="Seed data from VC dataset")
    p_seed.add_argument("--dataset", help="Path to dataset JSON")

    # prep-finetune
    p_prep = subparsers.add_parser("prep-finetune", help="Prepare fine-tuning dataset")
    p_prep.add_argument("--dataset", help="Path to source dataset")
    p_prep.add_argument("--output", help="Output path for training data")

    # finetune
    p_ft = subparsers.add_parser("finetune", help="Run LoRA fine-tuning")
    p_ft.add_argument("--model", help="Base model name")
    p_ft.add_argument("--dataset", help="Training data path")
    p_ft.add_argument("--output", help="Output directory for fine-tuned model")
    p_ft.add_argument("--epochs", type=int, help="Number of training epochs")
    p_ft.add_argument("--batch-size", type=int, help="Training batch size")
    p_ft.add_argument("--no-quantize", action="store_true", help="Disable 4-bit quantization")

    # benchmark
    p_bench = subparsers.add_parser("benchmark", help="Run evaluation benchmark")
    p_bench.add_argument("--dataset", help="Dataset path")
    p_bench.add_argument("--limit", type=int, default=10, help="Number of test cases")
    p_bench.add_argument("--threshold", type=float, default=0.6, help="Pass/fail threshold")

    # stats
    subparsers.add_parser("stats", help="Show system statistics")

    args = parser.parse_args()

    commands = {
        "seed": cmd_seed,
        "prep-finetune": cmd_prep_finetune,
        "finetune": cmd_finetune,
        "benchmark": cmd_benchmark,
        "stats": cmd_stats,
    }

    if args.command in commands:
        commands[args.command](args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
