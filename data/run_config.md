# Run configuration (frozen before retrieval)
Text model: intfloat/multilingual-e5-large (0.65 dense) + BM25, whitespace tokens (0.35); min-max normalised
Text source (PDF extractor or M19RDB.md) and preprocessing: PDF text layer via PyMuPDF, one page per unit, no cleaning
Visual model: clip-ViT-B-32 (images) + sentence-transformers/clip-ViT-B-32-multilingual-v1 (queries)
Page image DPI: 120
Hybrid fusion method and weights: RRF, k=60, equal weights, top 10 from each
Metrics: Recall/MRR/nDCG @10
Recall definition (any evidence page / all pages): fraction of all gold pages found in top 10
