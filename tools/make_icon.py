"""Draw the application icon: a cat face on the app's blue. Run: python3 tools/make_icon.py"""

from pathlib import Path

from PIL import Image, ImageDraw

SIZE = 1024  # drawn large, then scaled down for smooth edges
BLUE, WHITE, INK, PINK = "#2a78d6", "#fcfcfb", "#0b0b0b", "#e87ba4"


def draw_icon() -> Image.Image:
    image = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((0, 0, SIZE - 1, SIZE - 1), radius=220, fill=BLUE)

    # ears, then the head on top of them
    draw.polygon([(200, 470), (236, 170), (470, 330)], fill=WHITE)
    draw.polygon([(824, 470), (788, 170), (554, 330)], fill=WHITE)
    draw.polygon([(262, 400), (278, 250), (396, 332)], fill=PINK)
    draw.polygon([(762, 400), (746, 250), (628, 332)], fill=PINK)
    draw.ellipse((176, 290, 848, 880), fill=WHITE)

    # happy closed eyes
    for left in (316, 568):
        draw.arc((left, 500, left + 140, 640), start=200, end=340, fill=INK, width=30)
    # nose and smile
    draw.polygon([(478, 648), (546, 648), (512, 690)], fill=PINK)
    draw.arc((416, 640, 516, 760), start=20, end=160, fill=INK, width=24)
    draw.arc((508, 640, 608, 760), start=20, end=160, fill=INK, width=24)
    # whiskers
    for y1, y2 in ((660, 640), (712, 720)):
        draw.line([(120, y2), (300, y1)], fill=INK, width=14)
        draw.line([(904, y2), (724, y1)], fill=INK, width=14)
    return image


if __name__ == "__main__":
    assets = Path(__file__).resolve().parent.parent / "assets"
    assets.mkdir(exist_ok=True)
    icon = draw_icon()
    for size in (256, 64):
        icon.resize((size, size), Image.LANCZOS).save(assets / f"icon-{size}.png")
    print("Icons written to", assets)
