"""Semantic classes and visualization colors for the toJW dataset.

The class IDs in ``palette`` are the values used for model training. Colors are
only a visualization aid and can be changed without changing the class IDs.
"""

# Stable semantic class order used by the model: 0..10.
LABELS = [
    "beijing",
    "shulin",
    "caodi",
    "baiyoulu",
    "shuinilu",
    "jianzhu",
    "nitulu",
    "shashilu",
    "shuiti",
    "shadi",
    "bingxuedi",
]

LABELS_ZH = [
    "背景",
    "树林",
    "草地",
    "柏油路",
    "水泥路",
    "建筑",
    "泥土路",
    "砂石路",
    "水体",
    "沙地",
    "冰雪地",
]

# Colors embedded in the original mask files. The conversion script uses
# these RGB values to recover semantic IDs, independent of PNG palette slots.
SOURCE_PALETTE = {
    0: (92, 92, 229),     # 背景
    1: (245, 214, 49),    # 树林
    2: (237, 58, 101),    # 草地
    3: (92, 229, 204),    # 柏油路
    4: (240, 255, 147),   # 水泥路
    5: (61, 80, 255),     # 建筑
    6: (68, 227, 54),     # 泥土路
    7: (224, 84, 75),     # 砂石路
    8: (229, 182, 92),    # 水体
    9: (243, 152, 132),   # 沙地
    10: (92, 229, 114),   # 冰雪地
}

# Intuitive, high-contrast visualization palette.
palette = {
    0: (0, 0, 0),        # 背景：黑色
    1: (0, 100, 0),      # 树林：深绿色
    2: (124, 252, 0),    # 草地：亮绿色
    3: (70, 70, 70),     # 柏油路：深灰色
    4: (190, 190, 190),  # 水泥路：浅灰色
    5: (220, 20, 60),    # 建筑：红色
    6: (139, 69, 19),    # 泥土路：棕色
    7: (205, 133, 63),   # 砂石路：橙棕色
    8: (0, 120, 255),    # 水体：蓝色
    9: (255, 215, 0),    # 沙地：金黄色
    10: (230, 250, 255), # 冰雪地：冰蓝白色
}

PALETTE = palette

# train：1425 张原图，12620 个切片
# val：305 张原图，2956 个切片
# test：306 张原图，2782 个切片