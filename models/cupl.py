# Adapted from https://github.com/sarahpratt/CuPL (commit 719619c), classify_imagenet.py: zeroshot_classifier_gpt (use_both=False)
# Changes: take prompts as an argument instead of reading imagenet_prompts/CuPL_image_prompts.json; use the clip_model argument instead of the module-level model

import paths

import torch
import clip
from tqdm import tqdm


def zeroshot_classifier_gpt(prompts, clip_model):
    """prompts: one list of sentences per class, in classnames order. Returns a [D, C] tensor on cuda."""

    with torch.no_grad():
        zeroshot_weights = []
        for texts in tqdm(prompts):
            texts = clip.tokenize(texts, truncate=True).cuda()
            class_embeddings = clip_model.encode_text(texts)
            class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
            class_embedding = class_embeddings.mean(dim=0)
            class_embedding /= class_embedding.norm()
            zeroshot_weights.append(class_embedding)

        zeroshot_weights = torch.stack(zeroshot_weights, dim=1).cuda()
    return zeroshot_weights