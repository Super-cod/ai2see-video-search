"""Precompute scene details and person-centered CLIP views on the frame grid."""
import numpy as np
from PIL import Image

PEOPLE = 6
POSE_ID = "torchvision/keypointrcnn_resnet50_fpn:COCO_V1"


def load_pose(device):
    from torchvision.models.detection import (
        KeypointRCNN_ResNet50_FPN_Weights, keypointrcnn_resnet50_fpn,
    )
    return keypointrcnn_resnet50_fpn(
        weights=KeypointRCNN_ResNet50_FPN_Weights.COCO_V1, min_size=448,
        max_size=800, box_score_thresh=0.60, box_detections_per_img=PEOPLE,
    ).eval().to(device)


def detail_views(img):
    """Three overlapping strips near the horizon, including both edges."""
    w, h = img.size
    return [img.crop((round(x*w), round(.18*h), round((x+.4)*w), round(.82*h)))
            for x in (0., .3, .6)]


def person_view(img, box):
    w, h = img.size
    left, top, right, bottom = box
    size = min(w, h, max(.28*h, 1.5*(bottom-top), 1.5*(right-left)))
    x = max(0, min(w-size, (left+right-size)/2))
    y = max(0, min(h-size, (top+bottom-size)/2))
    return img.crop((x, y, x+size, y+size))


def torso_rgb(img, points):
    # Sample between shoulders and hips, avoiding background at box edges.
    center = points[[5, 6, 11, 12], :2].mean(axis=0)
    radius = max(2, round(np.linalg.norm(points[5, :2]-points[6, :2])*.22))
    x, y = center.round().astype(int)
    patch = np.asarray(img)[max(0, y-radius):y+radius, max(0, x-radius):x+radius]
    return np.median(patch.reshape(-1, 3), axis=0) if patch.size else np.zeros(3)


def encode_regions(paths, encoder, model):
    import torch
    from torchvision.transforms.functional import to_tensor
    n = len(paths)
    parts = {
        "tiles": np.zeros((n, 3, encoder.dim), np.float16),
        "people": np.zeros((n, PEOPLE, encoder.dim), np.float16),
        "boxes": np.zeros((n, PEOPLE, 4), np.float32),
        "joints": np.zeros((n, PEOPLE, 17, 3), np.float32),
        "rgb": np.zeros((n, PEOPLE, 3), np.uint8),
    }
    batch = 2 if str(encoder.device).startswith("cuda") else 1
    for start in range(0, n, batch):
        frames = [Image.open(p).convert("RGB") for p in paths[start:start+batch]]
        with torch.inference_mode():
            detections = model([to_tensor(im).to(encoder.device) for im in frames])
        views, slots = [], []
        for i, (img, det) in enumerate(zip(frames, detections), start):
            for j, tile in enumerate(detail_views(img)):
                views.append(tile)
                slots.append(("tiles", i, j))
            w, h = img.size
            boxes = det["boxes"].cpu().numpy()
            joints = det["keypoints"].cpu().numpy()
            confidence = det["keypoints_scores"].cpu().numpy()
            for j, (box, points) in enumerate(zip(boxes, joints)):
                views.append(person_view(img, box))
                slots.append(("people", i, j))
                parts["boxes"][i, j] = box / [w, h, w, h]
                parts["joints"][i, j, :, :2] = points[:, :2] / [w, h]
                parts["joints"][i, j, :, 2] = confidence[j]
                parts["rgb"][i, j] = torso_rgb(img, points)
        for (key, i, j), vec in zip(slots, encoder.embed_crops(views)):
            parts[key][i, j] = vec
    return parts
