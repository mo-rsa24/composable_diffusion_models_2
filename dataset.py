# /models/dataset.py
import torch
from torch.utils.data import Dataset
from torchvision.transforms import Compose, ToTensor, Lambda, Grayscale, GaussianBlur
from PIL import Image, ImageDraw, ImageFilter
import random
import math


class ExpertDataset(Dataset):
    """
    A dataset that generates images for a single, specific "expert" class.
    It can be configured to train either a SHAPE expert (grayscale, specific shape)
    or a COLOR expert (specific color, blurred shape).

    Crucially, it introduces significant data augmentation (random position, size,
    and rotation) to ensure the model learns a generalizable concept, not just
    memorizing a single image.
    """

    def __init__(self, expert_type: str, expert_class: str, size: int = 5000, img_size: int = 64):
        """
        Args:
            expert_type (str): The type of expert to train. Must be 'shape' or 'color'.
            expert_class (str): The specific class for the expert.
                                For 'shape': 'circle', 'square', 'triangle'.
                                For 'color': 'red', 'green', 'blue'.
            size (int): The total number of images in the dataset.
            img_size (int): The size of the generated images (img_size x img_size).
        """
        assert expert_type in ['shape', 'color'], "expert_type must be 'shape' or 'color'"
        self.expert_type = expert_type
        self.expert_class = expert_class
        self.size = size
        self.img_size = img_size

        # Define the possible shapes and colors
        self.all_shapes = ["circle", "square", "triangle"]
        self.all_colors = ["red", "green", "blue"]

        # Validate the expert_class
        if self.expert_type == 'shape':
            assert self.expert_class in self.all_shapes, f"Invalid shape: {self.expert_class}"
            self.shape_to_draw = self.expert_class
            # For shape experts, the color is always white on a black background.
            self.color_to_draw = "white"
        else:  # color expert
            assert self.expert_class in self.all_colors, f"Invalid color: {self.expert_class}"
            self.color_to_draw = self.expert_class
            # For color experts, the shape is chosen randomly.
            self.shape_to_draw = None

        # Define the appropriate image transforms
        self.transform = self._get_transform()

    def _get_transform(self):
        """Returns the correct image processing pipeline based on the expert type."""
        transforms = [
            ToTensor(),
            Lambda(lambda t: (t * 2) - 1)  # Scale tensor values to [-1, 1]
        ]
        if self.expert_type == 'shape':
            # Shape experts work with grayscale images
            return Compose([Grayscale(num_output_channels=1)] + transforms)
        else:
            # Color experts work with blurred RGB images
            return Compose([
                               Lambda(lambda img: img.filter(ImageFilter.GaussianBlur(radius=5))),
                           ] + transforms)

    def __len__(self):
        return self.size

    def _draw_shape(self, draw, shape, color, rotation_angle):
        """Draws a single shape with random variations."""
        # --- 1. Randomize Size ---
        min_size = self.img_size // 4
        max_size = self.img_size // 2
        size = random.randint(min_size, max_size)

        # --- 2. Randomize Position ---
        # Ensure the shape is fully within the canvas
        max_offset = self.img_size - size - 1
        x_offset = random.randint(1, max_offset)
        y_offset = random.randint(1, max_offset)

        # Define bounding box
        top_left = (x_offset, y_offset)
        bottom_right = (x_offset + size, y_offset + size)

        # --- 3. Define Shape Coordinates (before rotation) ---
        if shape == "circle":
            draw.ellipse([top_left, bottom_right], fill=color)
            return  # No need to rotate a circle

        elif shape == "square":
            points = [
                (x_offset, y_offset),
                (x_offset + size, y_offset),
                (x_offset + size, y_offset + size),
                (x_offset, y_offset + size)
            ]
        elif shape == "triangle":
            points = [
                (x_offset + size // 2, y_offset),
                (x_offset, y_offset + size),
                (x_offset + size, y_offset + size)
            ]

        # --- 4. Rotate and Draw Polygon ---
        center_x = x_offset + size / 2
        center_y = y_offset + size / 2
        angle_rad = math.radians(rotation_angle)

        rotated_points = []
        for x, y in points:
            x_shifted = x - center_x
            y_shifted = y - center_y
            x_rot = x_shifted * math.cos(angle_rad) - y_shifted * math.sin(angle_rad)
            y_rot = x_shifted * math.sin(angle_rad) + y_shifted * math.cos(angle_rad)
            rotated_points.append((x_rot + center_x, y_rot + center_y))

        draw.polygon(rotated_points, fill=color)

    def __getitem__(self, idx):
        # Determine the image mode (L for grayscale, RGB for color)
        mode = "L" if self.expert_type == 'shape' else "RGB"
        image = Image.new(mode, (self.img_size, self.img_size), "black")
        draw = ImageDraw.Draw(image)

        # For color experts, pick a random shape for each item
        shape = self.shape_to_draw or random.choice(self.all_shapes)

        # Randomize rotation for non-circular shapes
        rotation = random.randint(0, 359) if shape != 'circle' else 0

        self._draw_shape(draw, shape, self.color_to_draw, rotation)

        return self.transform(image)
