# Checkpoint 0 - CLIP reading notes

Sources: the CLIP paper (Radford et al., 2021) plus the four articles linked from
the assessment page (OpenAI blog, GeeksforGeeks, OpenCV, Hugging Face course).

## The idea

CLIP trains two encoders, one for images and one for text, to put a matching image
and caption close together in one shared embedding space. Training uses ~400M
image-text pairs scraped from the web (the WIT dataset). For each batch it builds
the full image x text cosine-similarity matrix and applies a symmetric
cross-entropy loss: pull the diagonal (true pairs) up, push everything else down.
No labels, no task-specific head - the supervision is the caption.

The result is a model that can score "how well does this text describe this
image" for arbitrary text, which is what makes zero-shot classification and
semantic search possible: embed the candidates, embed the query, take the cosine.

## Architecture

- Image tower: ViT (or ResNet). ViT-B/32 is 12 transformer layers over 7x7 = 49
  patches of 32x32 pixels plus a class token, projecting to 512 dimensions.
- Text tower: a 12-layer, 8-head, 63M-parameter transformer with a byte-pair
  tokenizer, also projecting to 512 dimensions.
- Both projections are trained together; swap either encoder and the space no
  longer lines up, so both must be retrained.

## Why it fits this task

Frame retrieval is exactly "score a description against an image": no training,
no per-query model, one index that any query text can be searched against. The
whole system is an image tower run once over the footage and a text tower run
once per query.

## What it is bad at (these shaped the design)

- Fine-grained detail: it knows "car", not the model year. Small objects in wide
  shots lose signal - directly relevant to the bicycle query.
- Counting: it understands "apples" better than "three apples".
- Composition and order: "X after Y" is not representable in a single-frame
  similarity, because each frame is scored independently. This is why the
  pipeline needs an explicit temporal layer.
- Bias and prompt sensitivity: results shift with the wording of the query, so
  the query text is normalised and three prompt phrasings are averaged.
- 224x224 input: the default preprocessing resizes the short side and
  centre-crops, which throws away the sides of a 16:9 frame.

## Decisions taken from the reading

1. Use the image tower as a frame index (one pass), the text tower per query.
2. Average three prompt templates per query to reduce wording sensitivity.
3. Squash the full frame to the square input instead of centre-cropping, so wide
   shots keep their edges.
4. Add a separate temporal layer rather than expecting the embedding to encode
   order.
5. Expect small-object weakness, and measure it (see the tiles probe).
