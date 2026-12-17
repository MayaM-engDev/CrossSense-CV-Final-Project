# Adapted from https://github.com/gaopengcuhk/Tip-Adapter (commit d0e2d6f), utils.py: pre_load_features
# Changes: store features in a backbone-specific subdirectory under cache_dir (replacing '/' with '-') and ensure the directory exists
import os
import paths
from tqdm import tqdm
import torch


def pre_load_features(cfg, split, clip_model, loader):
    cache_dir = cfg['cache_dir']
    if 'backbone' in cfg:
        backbone_tag = cfg['backbone'].replace('/', '-')
        if os.path.basename(os.path.normpath(cache_dir)) != backbone_tag:
            cache_dir = os.path.join(cache_dir, backbone_tag)

    feat_path = os.path.join(cache_dir, split + "_f.pt")
    label_path = os.path.join(cache_dir, split + "_l.pt")

    if cfg['load_pre_feat'] == False:
        features, labels = [], []

        with torch.no_grad():
            for i, (images, target) in enumerate(tqdm(loader)):
                images, target = images.cuda(), target.cuda()
                image_features = clip_model.encode_image(images)
                image_features /= image_features.norm(dim=-1, keepdim=True)
                features.append(image_features)
                labels.append(target)

        features, labels = torch.cat(features), torch.cat(labels)

        os.makedirs(cache_dir, exist_ok=True)
        torch.save(features, feat_path)
        torch.save(labels, label_path)

    else:
        features = torch.load(feat_path)
        labels = torch.load(label_path)

    return features, labels
