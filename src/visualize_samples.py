"""Visualize sample images from the synthetic shapes dataset."""
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from datasets.synthetic_shapes import SyntheticShapesDataset

def visualize_samples(num_samples=6, seed=42):
    """Generate and display sample images with bounding boxes."""
    dataset = SyntheticShapesDataset(
        num_samples=num_samples,
        image_size=480,
        num_classes=3,
        min_objects=2,
        max_objects=8,
        min_size=0.05,
        max_size=0.3,
        allow_occlusion=True,
        background_noise=0.1,
        seed=seed,
        max_boxes=50,
        empty_class_id=0,
        normalize=False,  # Don't normalize for visualization
    )

    class_names = dataset.get_class_names()
    colors = ['none', 'red', 'green', 'blue']  # bg, rect, circle, triangle

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for idx, ax in enumerate(axes):
        if idx >= len(dataset):
            break

        image, (classes, boxes, mask, image_id) = dataset[idx]

        # Convert image tensor to numpy for display
        img_np = image.permute(1, 2, 0).numpy()
        img_np = (img_np * 255).astype(np.uint8)

        ax.imshow(img_np)
        ax.set_title(f"Sample {idx} - {mask.sum().item()} objects")

        # Draw bounding boxes
        valid_boxes = boxes[mask]
        valid_classes = classes[mask]

        for box, cls in zip(valid_boxes, valid_classes):
            cx, cy, w, h = box.numpy()
            # Convert from normalized cxcywh to pixel xyxy
            x1 = (cx - w/2) * 480
            y1 = (cy - h/2) * 480
            width = w * 480
            height = h * 480

            rect = patches.Rectangle(
                (x1, y1), width, height,
                linewidth=2,
                edgecolor=colors[cls.item()],
                facecolor='none'
            )
            ax.add_patch(rect)
            ax.text(x1, y1-5, class_names[cls.item()],
                   color=colors[cls.item()], fontsize=8, fontweight='bold')

        ax.axis('off')

    plt.tight_layout()
    plt.savefig('sample_images.png', dpi=150, bbox_inches='tight')
    print(f"Saved visualization to sample_images.png")

    # Print stats
    print(f"\nDataset statistics:")
    print(f"  Classes: {class_names}")
    print(f"  Image size: 480x480")
    print(f"  Objects per image: 2-8")
    print(f"  Shape size range: 5%-30% of image")

    # Count objects per class
    class_counts = {name: 0 for name in class_names}
    total_objects = 0
    for i in range(len(dataset)):
        _, (classes, _, mask, _) = dataset[i]
        for cls in classes[mask]:
            class_counts[class_names[cls.item()]] += 1
            total_objects += 1

    print(f"\nObject distribution in {len(dataset)} samples:")
    for name, count in class_counts.items():
        if name != 'background':
            print(f"  {name}: {count} ({100*count/total_objects:.1f}%)")
    print(f"  Total objects: {total_objects}")
    print(f"  Avg objects/image: {total_objects/len(dataset):.1f}")

if __name__ == "__main__":
    visualize_samples()
