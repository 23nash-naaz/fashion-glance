# Glance ML Internship Assignment: Multimodal Fashion & Context Retrieval

## 1. Approaches & Trade-offs

When designing a multimodal retrieval system, several architectural approaches can be taken, each with distinct trade-offs:

### Approach A: Vanilla Vision-Language Models (e.g., standard CLIP)
- **What it is**: Encoding the image and query text into a shared embedding space using a pre-trained foundational model like OpenAI's CLIP, then performing cosine similarity search.
- **Trade-offs**: 
  - *Pros*: Extremely fast, zero-shot capabilities, simple architecture (single dot product).
  - *Cons*: Suffers from the "bag-of-words" problem (poor compositionality—cannot distinguish "red shirt and blue pants" from "blue shirt and red pants"). Not fine-tuned for fine-grained fashion attributes (e.g., distinguishing subtle materials or cuts).
- **When to use**: Good as a baseline or for very broad, generic image retrieval where fine-grained precision is not critical.

### Approach B: Dense Retrieval + LLM/VLM Re-ranking (Agentic Approach)
- **What it is**: Retrieving top-K candidates using a dense vector index, then passing the images and query to a Vision-Language Model (like GPT-4V or LLaVA) to score or verify the match based on explicit logical constraints.
- **Trade-offs**:
  - *Pros*: Highest possible precision; excellent compositional understanding and reasoning.
  - *Cons*: Extremely slow and computationally expensive. Not scalable for real-time search over millions of items.
- **When to use**: Suitable for high-value queries where accuracy is paramount and latency constraints are loose (e.g., offline curation).

### Approach C: Two-Stage Decomposed Retrieval (Our Chosen Approach)
- **What it is**: Stage 1 performs fast dense retrieval using a domain-specific model (FashionSigLIP). Stage 2 decomposes the query into attribute facets (color, clothing type, environment) and re-ranks candidates by independently scoring each facet against the candidate's metadata and embeddings.
- **Trade-offs**:
  - *Pros*: Solves the compositionality problem without the massive latency of an LLM. Highly scalable. Domain-specific embeddings handle fashion nuances.
  - *Cons*: Requires an initial indexing step to extract structured metadata (e.g., via BLIP).
- **When to use**: Ideal for production e-commerce and fashion search where both low latency and high compositional precision are required.

---

## 2. Chosen Architecture

Our system implements **Approach C**, consisting of a two-stage pipeline designed specifically to handle the nuances of fashion queries and compositionality.

### Indexing Pipeline (Part A)
1. **Attribute Extraction**: We process raw images using BLIP (with conditional fashion prompting) to generate descriptive captions.
2. **Metadata Parsing**: A deterministic, rule-based parser extracts structured attributes (`color`, `clothing_type`, `environment`, `style`) from the captions.
3. **Embedding**: Images are encoded into 768-dimensional vectors using **Marqo-FashionSigLIP**, a model fine-tuned on fashion datasets using Generalized Contrastive Learning.
4. **Vector Storage**: Embeddings, captions, and structured metadata are stored in **ChromaDB**, an efficient local vector database optimized for HNSW search.

### Retrieval Pipeline (Part B)
1. **Query Decomposition**: A natural language query (e.g., "A red tie and a white shirt in a formal setting") is decomposed into distinct facets and sub-queries (`red tie`, `white shirt`, `formal setting`).
2. **Dense Retrieval (Recall)**: The query is encoded via FashionSigLIP and ChromaDB retrieves the top 50 candidates using approximate nearest neighbor search.
3. **Compositional Re-ranking (Precision)**: 
   - For each candidate, we independently calculate the FashionSigLIP similarity against each sub-query.
   - We apply a metadata match bonus if the candidate's indexed attributes match the query's required attributes.
   - The final score is a weighted fusion: `final_score = α * dense_score + β * attribute_score`.
   - This ensures that a candidate only ranks highly if it possesses *all* requested attributes, effectively solving CLIP's compositionality bottleneck.

---

## 3. Future Work

### Adding Locations (Cities, Places) and Weather
To extend this solution for location and weather contexts:
1. **Geocoding & Exif Data**: During indexing, extract GPS coordinates from image EXIF data. Use a reverse-geocoding API to append `city` and `country` to the ChromaDB metadata.
2. **Weather API Integration**: Cross-reference the image timestamp and location with historical weather APIs to append a `weather` attribute (e.g., `sunny`, `rainy`, `snow`) to the metadata.
3. **Query Time Enrichment**: If a user searches for "outfit for a rainy day in London", the query decomposer extracts the location and weather context, converting them into ChromaDB metadata filters (`{"city": "London", "weather": "rainy"}`) before performing the dense vector search.

### Improving Precision
1. **Cross-Encoder Re-ranking**: Replace the Stage 2 independent attribute scoring with a lightweight cross-encoder model (e.g., BLIP-2 ITM head) trained specifically on hard negatives (e.g., images that share the same colors but on different garments).
2. **Object Detection / Masking**: Use a model like Grounding DINO to extract bounding boxes for specific garments. Compute embeddings for individual cropped garments rather than just the holistic image. This allows searching directly against the "shirt" embedding vs the "pants" embedding, perfectly isolating attributes.
3. **Knowledge Distillation**: Fine-tune the FashionSigLIP model on a curated dataset of compositional triplets (query, positive match, hard negative mismatch) to force the base embedding space to become more composition-aware.

---

## 4. Codebase
**GitHub Repository**: [Insert GitHub Link Here]
- The codebase features clean, modular design with separated concerns (Indexer, Retriever, Config).
- Fully documented with docstrings and a comprehensive `README.md`.
- Implemented purely in Python using open-source libraries (`torch`, `transformers`, `open-clip-torch`, `chromadb`).
