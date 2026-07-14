# Multimodal Fashion & Context Retrieval Engine

An intelligent search engine that retrieves specific fashion images from a database based on natural language descriptions. The system understands **what** someone is wearing, **where** they are, and the **vibe** of their attire.

> **Key Innovation**: Goes beyond vanilla CLIP by combining **Marqo-FashionSigLIP** (fashion-specialized embeddings) with **BLIP captioning** (structured attribute extraction) and **compositional re-ranking** (attribute-level scoring) to solve CLIP's compositionality limitations.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Part A: INDEXER                       │
│                                                         │
│  Image → BLIP Caption → Attribute Parser → ChromaDB     │
│  Image → FashionSigLIP → 768-dim Vector → ChromaDB      │
└─────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────┐
│                   Part B: RETRIEVER                     │
│                                                         │
│  Query → Decompose → Dense Retrieve → Re-Rank → Top-K  │
│                                                         │
│  Stage 1: FashionSigLIP query encoding + ChromaDB ANN   │
│  Stage 2: Compositional attribute-level re-scoring      │
└─────────────────────────────────────────────────────────┘
```

## Why Better Than Vanilla CLIP

| Problem | Our Solution |
|:--------|:-------------|
| Bag-of-words (can't distinguish "red shirt blue pants" from "blue shirt red pants") | Query decomposition into independent attribute facets + per-facet scoring |
| Not fashion-aware | Marqo-FashionSigLIP fine-tuned with GCL on 7 fashion facets |
| No context understanding | BLIP scene captioning extracts environment metadata |
| Single embedding bottleneck | Two-stage retrieval: dense recall → attribute precision |

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Build the Index (Part A)

```bash
# Index 1000 images (default)
python run_indexer.py

# Index all 3200 images
python run_indexer.py --max-images 0

# Check index statistics
python run_indexer.py --stats
```

### 3. Search (Part B)

```bash
# Single query
python run_search.py "A person in a bright yellow raincoat"

# Run all evaluation queries
python run_search.py --eval

# Compare our approach vs vanilla CLIP
python run_search.py --compare "A red tie and a white shirt in a formal setting"

# Interactive mode
python run_search.py --interactive
```

## Project Structure

```
├── test/                          # Fashionpedia images (3200 JPGs)
├── src/
│   ├── config.py                  # Configuration constants & hyperparameters
│   ├── indexer/
│   │   ├── captioner.py           # BLIP image captioning
│   │   ├── embedder.py            # FashionSigLIP embedding
│   │   ├── attribute_parser.py    # Caption → structured attributes
│   │   └── index_builder.py       # Orchestrates full indexing pipeline
│   ├── retriever/
│   │   ├── query_decomposer.py    # Query → attribute facets
│   │   ├── dense_retriever.py     # Stage 1: ChromaDB vector search
│   │   ├── reranker.py            # Stage 2: Compositional re-ranking
│   │   └── search_engine.py       # Unified search API
│   └── evaluation/
│       └── evaluate.py            # Benchmark evaluation + visualization
├── run_indexer.py                 # CLI: build the index
├── run_search.py                  # CLI: query the index
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## Technical Details

### Models Used

- **Marqo-FashionSigLIP** (`Marqo/marqo-fashionSigLIP`): A ViT-B/16 SigLIP model fine-tuned with Generalized Contrastive Learning on fashion data across 7 facets (descriptions, titles, colors, details, categories, keywords, materials). Produces 768-dim normalized embeddings.

- **BLIP** (`Salesforce/blip-image-captioning-large`): Vision-language model for generating image descriptions. Used with a conditional prompt ("a photo of a person wearing") to steer captioning toward fashion content.

### Vector Store

- **ChromaDB**: Lightweight, embedded vector database with HNSW indexing for approximate nearest neighbor search. Stores embeddings, full captions, and structured metadata. No external services required.

### Compositional Re-Ranking Algorithm

```
final_score = α × dense_score + β × attribute_score

Where:
  α = 0.6 (holistic similarity weight)
  β = 0.4 (decomposed attribute weight)
  
  attribute_score = mean(sub_query_scores) + composition_bonus
  sub_query_score = FashionSigLIP_similarity(sub_query, image) + metadata_match_bonus
```

### Scalability

- **ChromaDB HNSW**: O(log N) search time — scales to millions of images
- **Batch processing**: Embedding computation is batched for GPU efficiency
- **Caching**: Captions and embeddings cached to disk, enabling incremental indexing
- **Modular design**: Each component is independently replaceable (swap ChromaDB for Pinecone, BLIP for LLaVA, etc.)

## Evaluation Queries

1. **Attribute Specific**: "A person in a bright yellow raincoat."
2. **Contextual/Place**: "Professional business attire inside a modern office."
3. **Complex Semantic**: "Someone wearing a blue shirt sitting on a park bench."
4. **Style Inference**: "Casual weekend outfit for a city walk."
5. **Compositional**: "A red tie and a white shirt in a formal setting."

## Future Work

### Location & Weather Extension
- Integrate **geocoding metadata** (city, GPS) with the attribute parser
- Add weather-aware retrieval by cross-referencing location data with weather APIs
- Extend the vocabulary with location-specific terms (e.g., "tropical", "arctic")

### Precision Improvements
- **Cross-encoder re-ranking**: Use a cross-attention model (e.g., BLIP-2 ITM head) as a Stage 3 re-ranker
- **Hard negative mining**: Fine-tune FashionSigLIP on compositionally similar but different images
- **User feedback loop**: Incorporate relevance feedback to adapt the retrieval weights

## License

This project is for educational/assignment purposes.
