"""Semantic classes and visualization colors for the toJW dataset.

The class IDs in ``palette`` are the values used for model training. Colors are
only a visualization aid and can be changed without changing the class IDs.
"""

# Stable semantic class order used by the model: 0..10.
LABELS = [
    "background",
    "forest",
    "grassland",
    "asphalt_road",
    "concrete_road",
    "building",
    "dirt_road",
    "gravel_road",
    "water",
    "sand",
    "ice_snow",
]

LABELS_EN = [
    "Background",
    "Forest",
    "Grassland",
    "Asphalt road",
    "Concrete road",
    "Building",
    "Dirt road",
    "Gravel road",
    "Water",
    "Sand",
    "Ice/snow",
]

# Colors embedded in the original mask files. The conversion script uses
# these RGB values to recover semantic IDs, independent of PNG palette slots.
SOURCE_PALETTE = {
    0: (92, 92, 229),     # Background
    1: (245, 214, 49),    # Forest
    2: (237, 58, 101),    # Grassland
    3: (92, 229, 204),    # Asphalt road
    4: (240, 255, 147),   # Concrete road
    5: (61, 80, 255),     # Building
    6: (68, 227, 54),     # Dirt road
    7: (224, 84, 75),     # Gravel road
    8: (229, 182, 92),    # Water
    9: (243, 152, 132),   # Sand
    10: (92, 229, 114),   # Ice/snow
}

# Intuitive, high-contrast visualization palette.
palette = {
    0: (0, 0, 0),        # Background: black
    1: (0, 100, 0),      # Forest: dark green
    2: (124, 252, 0),    # Grassland: bright green
    3: (70, 70, 70),     # Asphalt road: dark gray
    4: (190, 190, 190),  # Concrete road: light gray
    5: (220, 20, 60),    # Building: red
    6: (139, 69, 19),    # Dirt road: brown
    7: (205, 133, 63),   # Gravel road: orange-brown
    8: (0, 120, 255),    # Water: blue
    9: (255, 215, 0),    # Sand: golden yellow
    10: (230, 250, 255), # Ice/snow: icy blue-white
}

PALETTE = palette

# train: 1,425 source images, 12,620 tiles
# val: 305 source images, 2,956 tiles
# test: 306 source images, 2,782 tiles