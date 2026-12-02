import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.colors as mcolors


def interpolate_colors(color1, color2, num_colors):
    cmap = LinearSegmentedColormap.from_list('custom_cmap', [color1, color2], N=num_colors)
    colors = [cmap(i) for i in range(num_colors)]
    return colors

choice_colors = interpolate_colors(color2="#ff0000", color1="#ff75ac", num_colors=4)
plan_colors = interpolate_colors(color2="#0073ff", color1="#69d9ff", num_colors=4)


