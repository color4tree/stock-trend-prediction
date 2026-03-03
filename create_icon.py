"""Generate app icon for Stock Trend Prediction."""
from PIL import Image, ImageDraw
import os
import subprocess


def create_icon():
    """Create a trend prediction style icon with ML/chart motif."""
    size = 512
    img = Image.new('RGBA', (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Background - rounded rectangle (deep purple-blue)
    margin = 20
    draw.rounded_rectangle(
        [margin, margin, size - margin, size - margin],
        radius=80,
        fill=(30, 20, 60, 255)
    )

    # Inner background
    inner_margin = 40
    draw.rounded_rectangle(
        [inner_margin, inner_margin, size - inner_margin, size - inner_margin],
        radius=60,
        fill=(45, 30, 90, 255)
    )

    # Grid lines (subtle)
    grid_color = (70, 55, 120, 100)
    for y in range(100, 450, 70):
        draw.line([(60, y), (450, y)], fill=grid_color, width=1)
    for x in range(100, 450, 70):
        draw.line([(x, 80), (x, 440)], fill=grid_color, width=1)

    # Price line (historical data - white/gray)
    price_points = [
        (80, 300), (120, 280), (150, 310), (180, 270),
        (210, 290), (240, 250), (270, 260), (300, 230),
        (330, 240), (360, 210)
    ]
    draw.line(price_points, fill=(180, 180, 200, 200), width=4)

    # Bullish prediction zone (green, upward)
    pred_up = [
        (360, 210), (390, 190), (420, 160), (440, 130)
    ]
    draw.line(pred_up, fill=(46, 204, 113, 255), width=5)

    # Prediction confidence band (green, semi-transparent)
    band_upper = [(360, 200), (390, 175), (420, 140), (440, 105)]
    band_lower = [(360, 220), (390, 205), (420, 180), (440, 155)]
    band_points = band_upper + list(reversed(band_lower))
    draw.polygon(band_points, fill=(46, 204, 113, 60))

    # Bearish prediction (red, downward - dashed effect)
    pred_down_segments = [
        ((360, 210), (375, 225)),
        ((380, 230), (395, 250)),
        ((400, 255), (415, 280)),
        ((420, 285), (440, 310)),
    ]
    for start, end in pred_down_segments:
        draw.line([start, end], fill=(231, 76, 60, 150), width=3)

    # ML brain/node dots (representing neural network nodes)
    node_color = (52, 152, 219, 220)
    nodes = [(130, 370), (200, 390), (270, 360), (340, 380)]
    for nx, ny in nodes:
        draw.ellipse([nx - 8, ny - 8, nx + 8, ny + 8], fill=node_color)

    # Connections between nodes
    for i in range(len(nodes) - 1):
        draw.line([nodes[i], nodes[i + 1]], fill=(52, 152, 219, 120), width=2)

    # Connection from nodes up to prediction point
    draw.line([nodes[-1], (360, 210)], fill=(52, 152, 219, 80), width=2)

    # Arrow tip on bullish prediction
    draw.polygon(
        [(440, 130), (430, 145), (435, 138), (425, 150)],
        fill=(46, 204, 113, 255)
    )

    # Three small colored dots for 3-class output (top-right corner)
    draw.ellipse([400, 70, 416, 86], fill=(46, 204, 113, 255))   # Bullish green
    draw.ellipse([420, 70, 436, 86], fill=(150, 150, 150, 255))  # Sideways gray
    draw.ellipse([440, 70, 456, 86], fill=(231, 76, 60, 255))    # Bearish red

    # Save as PNG
    icon_path = 'icon_512.png'
    img.save(icon_path, 'PNG')
    print(f"Created {icon_path}")

    # Create iconset directory
    iconset_dir = 'StockTrendPrediction.iconset'
    os.makedirs(iconset_dir, exist_ok=True)

    # Generate all required sizes
    sizes = [16, 32, 64, 128, 256, 512]
    for s in sizes:
        resized = img.resize((s, s), Image.LANCZOS)
        resized.save(f'{iconset_dir}/icon_{s}x{s}.png', 'PNG')
        if s <= 256:
            resized2x = img.resize((s * 2, s * 2), Image.LANCZOS)
            resized2x.save(f'{iconset_dir}/icon_{s}x{s}@2x.png', 'PNG')

    print(f"Created iconset at {iconset_dir}")

    # Convert to .icns using iconutil
    icns_path = 'StockTrendPrediction.app/Contents/Resources/AppIcon.icns'
    try:
        subprocess.run(
            ['iconutil', '-c', 'icns', iconset_dir, '-o', icns_path],
            check=True
        )
        print(f"Created {icns_path}")
    except Exception as e:
        print(f"iconutil failed: {e}, copying PNG as fallback")


if __name__ == '__main__':
    create_icon()
