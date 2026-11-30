"""Score visible separation using TreeVGR boxes, SAM 2.1 and MoGe-2."""

import math


def original_boxes(boxes, processed_size, image_size):
    # The stage-one scorer uses pixel coordinates in the processed image.
    width, height = image_size
    pw, ph = processed_size
    result = []
    for box in boxes:
        if len(box) != 4 or not all(math.isfinite(value) for value in box):
            continue
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= pw and 0 <= y1 < y2 <= ph):
            continue
        scaled = tuple(round(value, 3) for value in (x1 * width / pw, y1 * height / ph,
                                                     x2 * width / pw, y2 * height / ph))
        if scaled not in result:
            result.append(scaled)
    return result if len(result) == 2 else []


def gaps(masks, points, valid):
    import numpy as np
    from scipy.ndimage import binary_erosion
    from scipy.spatial import cKDTree

    a, b = masks
    smaller = min(a.sum(), b.sum())
    if smaller < 16 or (a & b).sum() / smaller > 0.2:
        return {"eligible": False, "reason": "small_or_overlapping_masks"}

    finite = valid & np.isfinite(points).all(axis=-1) & (points[..., 2] > 0)
    boundary = [(mask & ~binary_erosion(mask)) & ~(a & b) for mask in (a, b)]
    if any(edge.sum() < 16 or (edge & finite).sum() / edge.sum() < 0.8 for edge in boundary):
        return {"eligible": False, "reason": "insufficient_valid_boundary"}
    left, right = [np.argwhere(edge & finite) for edge in boundary]
    d_left, i_left = cKDTree(right).query(left)
    d_right, i_right = cKDTree(left).query(right)
    distance = np.concatenate([d_left, d_right])
    diagonal = math.hypot(*a.shape)
    # Retain the nearby portions of the two visible boundaries. A robust
    # lower-tail statistic reduces reliance on a single noisy boundary pixel.
    near = distance <= np.quantile(distance, 0.1) + max(2, diagonal * 0.005)
    x = np.concatenate([left, right])[near]
    y = np.concatenate([right[i_left], left[i_right]])[near]
    if len(x) < 12:
        return {"eligible": False, "reason": "insufficient_boundary_pairs"}
    first, second = points[tuple(x.T)], points[tuple(y.T)]
    depth = float(np.median(np.concatenate([first[:, 2], second[:, 2]])))
    spatial_gap = float(np.quantile(np.linalg.norm(first - second, axis=1), 0.1))
    depth_gap = float(np.quantile(np.abs(first[:, 2] - second[:, 2]), 0.1))
    return {"eligible": True, "pairs": len(x), "gap_2d": float(np.quantile(distance, 0.1) / diagonal),
            "gap_depth_relative": depth_gap / depth, "gap_3d_relative": spatial_gap / depth,
            "gap_3d_m": spatial_gap}


class Geometry:
    def __init__(self, moge_path, sam_path, device, min_quality):
        from moge.model.v2 import MoGeModel
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.moge = MoGeModel.from_pretrained(str(moge_path)).to(device).eval()
        sam = build_sam2("configs/sam2.1/sam2.1_hiera_s.yaml", str(sam_path), device=device)
        self.sam = SAM2ImagePredictor(sam)
        self.device = device
        self.min_quality = min_quality

    def __call__(self, image, boxes, processed_size):
        import numpy as np
        import torch

        pair = original_boxes(boxes, processed_size, image.size)
        if not pair:
            return {"eligible": False, "reason": "requires_two_distinct_predicted_boxes"}
        rgb = np.asarray(image)
        with torch.inference_mode():
            self.sam.set_image(rgb)
            try:
                masks, quality = [], []
                for box in pair:
                    mask, confidence, _ = self.sam.predict(box=np.asarray(box, dtype=np.float32), multimask_output=False)
                    masks.append(np.asarray(mask).reshape(rgb.shape[:2]).astype(bool))
                    quality.append(float(confidence.item()))
            finally:
                self.sam.reset_predictor()
            if any(not math.isfinite(score) or score < self.min_quality for score in quality):
                return {"eligible": False, "reason": "low_mask_quality", "predicted_boxes": pair,
                        "sam_quality": [score if math.isfinite(score) else None for score in quality]}
            tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1).to(self.device, dtype=torch.float32) / 255
            result = self.moge.infer(tensor)
        measurement = gaps(masks, result["points"].cpu().numpy(), result["mask"].cpu().numpy())
        return dict(measurement, predicted_boxes=pair, sam_quality=quality)
