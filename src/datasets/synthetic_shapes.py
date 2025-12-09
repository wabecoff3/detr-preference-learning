"""
Synthetic Shapes Dataset Generator for Preference Learning Experiments.

Generates images with geometric shapes for controlled object detection experiments.
Supports multiple shape types with rotations and color variations.

Output format is compatible with the existing TorchCOCOLoader interface.
"""

import torch
import numpy as np
from torch.utils.data import Dataset
from torchvision.ops import box_convert
import cv2
from typing import List, Tuple, Optional, Dict
import json
import os


class SyntheticShapesDataset(Dataset):
    """
    Generates synthetic images with geometric shapes for object detection.

    Supports 8 shape classes with rotations and color variations for increased difficulty.

    Shape classes:
        0: background
        1: rectangle
        2: circle
        3: triangle
        4: pentagon
        5: hexagon
        6: star
        7: diamond
        8: cross

    Args:
        num_samples: Number of images to generate
        image_size: Size of generated images (square)
        num_classes: Number of shape classes to use (1-8)
        min_objects: Minimum objects per image
        max_objects: Maximum objects per image
        min_size: Minimum shape size (fraction of image)
        max_size: Maximum shape size (fraction of image)
        allow_occlusion: Whether shapes can overlap
        background_noise: Noise level for background (0-1)
        seed: Random seed for reproducibility
        max_boxes: Maximum boxes for padding (for DETR compatibility)
        empty_class_id: Class ID for empty/background class
        allow_rotations: Whether to rotate shapes randomly
        color_variation: Whether to use varied colors per shape (vs fixed per class)
    """

    SHAPE_NAMES = [
        "background", "rectangle", "circle", "triangle", "pentagon",
        "hexagon", "star", "diamond", "cross"
    ]

    # Base colors for each class (used when color_variation=False)
    BASE_COLORS = {
        1: (255, 0, 0),      # Red - rectangle
        2: (0, 255, 0),      # Green - circle
        3: (0, 0, 255),      # Blue - triangle
        4: (255, 255, 0),    # Yellow - pentagon
        5: (255, 0, 255),    # Magenta - hexagon
        6: (0, 255, 255),    # Cyan - star
        7: (255, 128, 0),    # Orange - diamond
        8: (128, 0, 255),    # Purple - cross
    }

    # Color palette for variation mode
    COLOR_PALETTE = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255),
        (255, 255, 0), (255, 0, 255), (0, 255, 255),
        (255, 128, 0), (128, 0, 255), (0, 128, 255),
        (255, 0, 128), (128, 255, 0), (0, 255, 128),
        (200, 100, 50), (50, 200, 100), (100, 50, 200),
        (180, 180, 50), (50, 180, 180), (180, 50, 180),
    ]

    def __init__(
        self,
        num_samples: int = 1000,
        image_size: int = 480,
        num_classes: int = 3,
        min_objects: int = 1,
        max_objects: int = 10,
        min_size: float = 0.05,
        max_size: float = 0.3,
        allow_occlusion: bool = True,
        background_noise: float = 0.1,
        seed: Optional[int] = None,
        max_boxes: int = 100,
        empty_class_id: int = 0,
        normalize: bool = True,
        allow_rotations: bool = False,
        color_variation: bool = False,
    ):
        self.num_samples = num_samples
        self.image_size = image_size
        self.num_classes = min(num_classes, 8)  # Max 8 shape types
        self.min_objects = min_objects
        self.max_objects = max_objects
        self.min_size = min_size
        self.max_size = max_size
        self.allow_occlusion = allow_occlusion
        self.background_noise = background_noise
        self.max_boxes = max_boxes
        self.empty_class_id = empty_class_id
        self.normalize = normalize
        self.allow_rotations = allow_rotations
        self.color_variation = color_variation

        if seed is not None:
            np.random.seed(seed)
            self.rng = np.random.RandomState(seed)
        else:
            self.rng = np.random.RandomState()

        # Pre-generate all samples for consistency
        self.samples = [self._generate_sample(i) for i in range(num_samples)]

        # ImageNet normalization stats (for ResNet backbone compatibility)
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def _get_color(self, class_id: int) -> Tuple[int, int, int]:
        """Get color for a shape, either fixed per class or random from palette."""
        if self.color_variation:
            return self.COLOR_PALETTE[self.rng.randint(0, len(self.COLOR_PALETTE))]
        else:
            return self.BASE_COLORS[class_id]

    def _rotate_points(self, points: np.ndarray, center: Tuple[int, int], angle: float) -> np.ndarray:
        """Rotate points around a center by given angle in degrees."""
        angle_rad = np.radians(angle)
        cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
        cx, cy = center

        rotated = np.zeros_like(points)
        for i, (px, py) in enumerate(points):
            dx, dy = px - cx, py - cy
            rotated[i, 0] = cx + dx * cos_a - dy * sin_a
            rotated[i, 1] = cy + dx * sin_a + dy * cos_a
        return rotated.astype(np.int32)

    def _get_bounding_box(self, points: np.ndarray) -> Tuple[int, int, int, int]:
        """Get axis-aligned bounding box for rotated shape."""
        x_min, y_min = points.min(axis=0)
        x_max, y_max = points.max(axis=0)
        return int(x_min), int(y_min), int(x_max - x_min), int(y_max - y_min)

    def _draw_polygon_shape(self, image: np.ndarray, n_sides: int,
                            cx: int, cy: int, radius: int,
                            color: Tuple, angle: float = 0) -> Tuple[int, int, int, int]:
        """Draw a regular polygon with n sides and return bounding box."""
        angles = np.linspace(0, 2 * np.pi, n_sides, endpoint=False) - np.pi/2 + np.radians(angle)
        points = np.array([
            [cx + radius * np.cos(a), cy + radius * np.sin(a)]
            for a in angles
        ], dtype=np.int32)

        cv2.fillPoly(image, [points], color)
        return self._get_bounding_box(points)

    def _draw_star(self, image: np.ndarray, cx: int, cy: int,
                   outer_r: int, inner_r: int, n_points: int,
                   color: Tuple, angle: float = 0) -> Tuple[int, int, int, int]:
        """Draw a star shape and return bounding box."""
        points = []
        for i in range(n_points * 2):
            r = outer_r if i % 2 == 0 else inner_r
            a = np.pi * i / n_points - np.pi/2 + np.radians(angle)
            points.append([cx + r * np.cos(a), cy + r * np.sin(a)])
        points = np.array(points, dtype=np.int32)

        cv2.fillPoly(image, [points], color)
        return self._get_bounding_box(points)

    def _draw_cross(self, image: np.ndarray, cx: int, cy: int,
                    size: int, thickness: int, color: Tuple,
                    angle: float = 0) -> Tuple[int, int, int, int]:
        """Draw a cross/plus shape and return bounding box."""
        half = size // 2
        t = thickness // 2

        # Cross as two rectangles
        points = np.array([
            # Horizontal bar
            [cx - half, cy - t],
            [cx + half, cy - t],
            [cx + half, cy + t],
            [cx - half, cy + t],
        ], dtype=np.float32)

        points2 = np.array([
            # Vertical bar
            [cx - t, cy - half],
            [cx + t, cy - half],
            [cx + t, cy + half],
            [cx - t, cy + half],
        ], dtype=np.float32)

        if angle != 0:
            points = self._rotate_points(points, (cx, cy), angle).astype(np.int32)
            points2 = self._rotate_points(points2, (cx, cy), angle).astype(np.int32)
        else:
            points = points.astype(np.int32)
            points2 = points2.astype(np.int32)

        cv2.fillPoly(image, [points], color)
        cv2.fillPoly(image, [points2], color)

        all_points = np.vstack([points, points2])
        return self._get_bounding_box(all_points)

    def _generate_sample(self, idx: int) -> Dict:
        """Generate a single sample with image and annotations."""
        # Create background
        if self.background_noise > 0:
            image = (self.rng.rand(self.image_size, self.image_size, 3) * 255 * self.background_noise).astype(np.uint8)
            image = image + int(255 * (1 - self.background_noise) * 0.5)  # Gray base
            image = np.clip(image, 0, 255).astype(np.uint8)
        else:
            image = np.ones((self.image_size, self.image_size, 3), dtype=np.uint8) * 128

        # Determine number of objects
        num_objects = self.rng.randint(self.min_objects, self.max_objects + 1)

        boxes = []
        classes = []

        for _ in range(num_objects):
            # Random class (1-indexed, 0 is background)
            class_id = self.rng.randint(1, self.num_classes + 1)

            # Random size
            size_frac = self.rng.uniform(self.min_size, self.max_size)
            size = int(size_frac * self.image_size)

            # Random rotation if enabled
            angle = self.rng.uniform(0, 360) if self.allow_rotations else 0

            # Random position (ensure shape fits in image with margin for rotation)
            margin = size // 2 if self.allow_rotations else 0
            max_pos = self.image_size - size - margin
            min_pos = margin
            if max_pos <= min_pos:
                continue
            x = self.rng.randint(min_pos, max_pos)
            y = self.rng.randint(min_pos, max_pos)

            # Center position
            cx = x + size // 2
            cy = y + size // 2
            radius = size // 2

            # Check for occlusion if not allowed
            if not self.allow_occlusion and boxes:
                overlaps = False
                for bx, by, bw, bh in boxes:
                    if not (x + size < bx or x > bx + bw or y + size < by or y > by + bh):
                        overlaps = True
                        break
                if overlaps:
                    continue

            # Get color
            color = self._get_color(class_id)

            # Draw shape based on class
            if class_id == 1:  # Rectangle
                if self.allow_rotations and angle != 0:
                    pts = np.array([
                        [x, y], [x + size, y],
                        [x + size, y + size], [x, y + size]
                    ], dtype=np.float32)
                    pts = self._rotate_points(pts, (cx, cy), angle)
                    cv2.fillPoly(image, [pts], color)
                    box = self._get_bounding_box(pts)
                else:
                    cv2.rectangle(image, (x, y), (x + size, y + size), color, -1)
                    box = (x, y, size, size)

            elif class_id == 2:  # Circle (rotation doesn't matter)
                cv2.circle(image, (cx, cy), radius, color, -1)
                box = (x, y, size, size)

            elif class_id == 3:  # Triangle
                pts = np.array([
                    [cx, y],
                    [x, y + size],
                    [x + size, y + size]
                ], dtype=np.float32)
                if self.allow_rotations:
                    pts = self._rotate_points(pts, (cx, cy), angle)
                cv2.fillPoly(image, [pts.astype(np.int32)], color)
                box = self._get_bounding_box(pts.astype(np.int32))

            elif class_id == 4:  # Pentagon
                box = self._draw_polygon_shape(image, 5, cx, cy, radius, color, angle)

            elif class_id == 5:  # Hexagon
                box = self._draw_polygon_shape(image, 6, cx, cy, radius, color, angle)

            elif class_id == 6:  # Star (5-pointed)
                inner_r = radius // 2
                box = self._draw_star(image, cx, cy, radius, inner_r, 5, color, angle)

            elif class_id == 7:  # Diamond (rotated square)
                pts = np.array([
                    [cx, y],
                    [x + size, cy],
                    [cx, y + size],
                    [x, cy]
                ], dtype=np.float32)
                if self.allow_rotations:
                    pts = self._rotate_points(pts, (cx, cy), angle)
                cv2.fillPoly(image, [pts.astype(np.int32)], color)
                box = self._get_bounding_box(pts.astype(np.int32))

            elif class_id == 8:  # Cross
                thickness = max(size // 4, 5)
                box = self._draw_cross(image, cx, cy, size, thickness, color, angle)

            boxes.append(box)
            classes.append(class_id)

        return {
            "image": image,
            "boxes": boxes,  # (x, y, w, h) format
            "classes": classes,
        }

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]:
        """
        Returns data in TorchCOCOLoader-compatible format.

        Returns:
            input_: Image tensor (3, H, W), normalized
            target: Tuple of (classes, boxes, mask, image_id)
                - classes: (max_boxes,) class labels
                - boxes: (max_boxes, 4) boxes in cxcywh normalized format
                - mask: (max_boxes,) boolean mask for valid boxes
                - image_id: (1,) image index
        """
        sample = self.samples[idx]

        # Convert image to tensor and normalize
        image = torch.from_numpy(sample["image"]).permute(2, 0, 1).float() / 255.0
        if self.normalize:
            image = (image - self.mean) / self.std

        # Convert boxes to normalized cxcywh format
        boxes = sample["boxes"]
        classes = sample["classes"]

        if len(boxes) > 0:
            boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
            # Convert xywh to xyxy
            boxes_xyxy = boxes_tensor.clone()
            boxes_xyxy[:, 2] = boxes_tensor[:, 0] + boxes_tensor[:, 2]
            boxes_xyxy[:, 3] = boxes_tensor[:, 1] + boxes_tensor[:, 3]
            # Clamp to image bounds
            boxes_xyxy = boxes_xyxy.clamp(0, self.image_size)
            # Normalize
            boxes_xyxy[:, [0, 2]] /= self.image_size
            boxes_xyxy[:, [1, 3]] /= self.image_size
            # Convert to cxcywh
            boxes_cxcywh = box_convert(boxes_xyxy, in_fmt="xyxy", out_fmt="cxcywh")

            classes_tensor = torch.tensor(classes, dtype=torch.int64)
        else:
            boxes_cxcywh = torch.zeros((0, 4), dtype=torch.float32)
            classes_tensor = torch.zeros((0,), dtype=torch.int64)

        # Pad to max_boxes
        num_objects = len(classes)

        padded_boxes = torch.zeros((self.max_boxes, 4), dtype=torch.float32)
        padded_classes = torch.full((self.max_boxes,), self.empty_class_id, dtype=torch.int64)
        mask = torch.zeros((self.max_boxes,), dtype=torch.bool)

        if num_objects > 0:
            n = min(num_objects, self.max_boxes)
            padded_boxes[:n] = boxes_cxcywh[:n]
            padded_classes[:n] = classes_tensor[:n]
            mask[:n] = True

        image_id = torch.tensor([idx], dtype=torch.int64)

        return image, (padded_classes, padded_boxes, mask, image_id)

    def get_class_names(self) -> List[str]:
        """Return class names for this dataset."""
        return self.SHAPE_NAMES[:self.num_classes + 1]

    def save_coco_format(self, output_dir: str, split: str = "train"):
        """
        Save dataset in COCO format for compatibility with existing loaders.

        Args:
            output_dir: Directory to save images and annotations
            split: Dataset split name (train, val, test)
        """
        images_dir = os.path.join(output_dir, split)
        os.makedirs(images_dir, exist_ok=True)

        coco_data = {
            "images": [],
            "annotations": [],
            "categories": [
                {"id": i, "name": name}
                for i, name in enumerate(self.get_class_names())
            ]
        }

        ann_id = 0
        for idx in range(len(self)):
            sample = self.samples[idx]

            # Save image
            img_filename = f"{idx:06d}.png"
            img_path = os.path.join(images_dir, img_filename)
            cv2.imwrite(img_path, cv2.cvtColor(sample["image"], cv2.COLOR_RGB2BGR))

            # Add image info
            coco_data["images"].append({
                "id": idx,
                "file_name": img_filename,
                "width": self.image_size,
                "height": self.image_size,
            })

            # Add annotations
            for box, class_id in zip(sample["boxes"], sample["classes"]):
                x, y, w, h = box
                coco_data["annotations"].append({
                    "id": ann_id,
                    "image_id": idx,
                    "category_id": class_id,
                    "bbox": [x, y, w, h],
                    "area": w * h,
                    "iscrowd": 0,
                })
                ann_id += 1

        # Save annotations
        ann_path = os.path.join(output_dir, f"{split}_annotations.json")
        with open(ann_path, "w") as f:
            json.dump(coco_data, f)

        print(f"Saved {len(self)} images to {images_dir}")
        print(f"Saved annotations to {ann_path}")


def collate_fn(batch):
    """Collate function compatible with existing DETR training code."""
    images = torch.stack([item[0] for item in batch])
    classes = torch.stack([item[1][0] for item in batch])
    boxes = torch.stack([item[1][1] for item in batch])
    masks = torch.stack([item[1][2].to(dtype=torch.long) for item in batch])
    image_ids = torch.stack([item[1][3] for item in batch])
    return images, (classes, boxes, masks, image_ids)


if __name__ == "__main__":
    # Quick test
    dataset = SyntheticShapesDataset(
        num_samples=10,
        image_size=480,
        num_classes=8,
        min_objects=2,
        max_objects=8,
        allow_rotations=True,
        color_variation=True,
        seed=42,
    )

    print(f"Dataset size: {len(dataset)}")
    print(f"Class names: {dataset.get_class_names()}")

    # Test a sample
    image, (classes, boxes, mask, image_id) = dataset[0]
    print(f"Image shape: {image.shape}")
    print(f"Classes shape: {classes.shape}, non-empty: {mask.sum().item()}")
    print(f"Boxes shape: {boxes.shape}")
    print(f"Valid classes: {classes[mask]}")
    print(f"Valid boxes: {boxes[mask]}")
