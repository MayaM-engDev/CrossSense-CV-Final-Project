import paths

import json
import torch
import clip
from tqdm import tqdm


def zeroshot_classifier_gpt(classnames, textnames, templates, use_both):
    with open(PATH_TO_PROMPTS) as f:
        gpt3_prompts = json.load(f)

    with torch.no_grad():
        zeroshot_weights = []
        i = 0
        for classname in tqdm(classnames):
            if use_both:
                texts = [template.format(textnames[i]) for template in templates]
            else:
                texts = []

            for t in gpt3_prompts[textnames[i]]:
                texts.append(t)
            texts = clip.tokenize(texts, truncate=True).cuda() #tokenize
            class_embeddings = model.encode_text(texts) #embed with text encoder
            class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
            class_embedding = class_embeddings.mean(dim=0)
            class_embedding /= class_embedding.norm()
            zeroshot_weights.append(class_embedding)
            i += 1

        zeroshot_weights = torch.stack(zeroshot_weights, dim=1).cuda()
    return zeroshot_weights