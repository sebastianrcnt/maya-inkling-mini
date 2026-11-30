#!/usr/bin/env python3
"""Synthetic test pictures for the resident vision encoder (shapes and text drawn with PIL, nothing else read).

    python tools/vision/synth_images.py OUT_DIR     -> OUT_DIR/<name>.png and OUT_DIR/answers.json

Each picture has a question with a short answer the model should get right, so the resident encoder (RTX 3060 Ti)
and the VLEND one (on the RTX 3090) can be compared on the answers as well as on the embeddings."""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def font(size):
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def red_circle(n=512):
    im = Image.new("RGB", (n, n), "white")
    d = ImageDraw.Draw(im)
    d.ellipse((n * 0.2, n * 0.2, n * 0.8, n * 0.8), fill=(220, 20, 20))
    return im


def text_card(w=1024, h=256, text="HELLO 4217"):
    im = Image.new("RGB", (w, h), "white")
    ImageDraw.Draw(im).text((w // 2, h // 2), text, fill="black", font=font(h // 3), anchor="mm")
    return im


def counting(n=768):
    im = Image.new("RGB", (n, n), (245, 245, 245))
    d = ImageDraw.Draw(im)
    s = n // 8
    for i, (x, y) in enumerate([(1, 1), (4, 1), (6, 4)]):                     # 3 blue squares
        d.rectangle((x * s, y * s, x * s + s, y * s + s), fill=(30, 60, 220))
    for x, y in [(1, 5), (4, 5)]:                                              # 2 green triangles
        d.polygon([(x * s + s // 2, y * s), (x * s, y * s + s), (x * s + s, y * s + s)], fill=(20, 160, 40))
    return im


def label_board(w=1536, h=1536):
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    d.rectangle((60, 60, w - 60, h - 60), outline="black", width=8)
    d.text((w // 2, 300), "TOTAL: 7351", fill="black", font=font(140), anchor="mm")
    d.ellipse((300, 700, 700, 1100), fill=(250, 200, 0))
    d.rectangle((900, 700, 1300, 1100), fill=(120, 0, 160))
    return im


def grid_numbers(w=2048, h=1536):
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    f = font(90)
    for r in range(3):
        for c in range(4):
            x0, y0 = c * w // 4, r * h // 3
            d.rectangle((x0 + 10, y0 + 10, x0 + w // 4 - 10, y0 + h // 3 - 10), outline=(0, 0, 0), width=6)
            d.text((x0 + w // 8, y0 + h // 6), str(r * 4 + c + 1), fill="black", font=f, anchor="mm")
    d.rectangle((3 * w // 4 + 20, 2 * h // 3 + 20, w - 20, h - 20), fill=(220, 20, 20))   # cell 12 is red
    return im


def small_star(n=192):
    im = Image.new("RGB", (n, n), (10, 10, 60))
    d = ImageDraw.Draw(im)
    import math
    pts = [(n / 2 + (n * 0.42 if i % 2 == 0 else n * 0.17) * math.sin(i * math.pi / 5),
            n / 2 - (n * 0.42 if i % 2 == 0 else n * 0.17) * math.cos(i * math.pi / 5)) for i in range(10)]
    d.polygon(pts, fill=(255, 220, 0))
    return im


CASES = {
    "star192": (small_star, "What shape is in this picture and what color is it? Answer in a few words.", ["star", "yellow"]),
    "circle512": (red_circle, "What shape is in this picture and what color is it? Answer in a few words.", ["circle", "red"]),
    "text1024x256": (text_card, "What text is written in the picture? Reply with the text only.", ["HELLO 4217"]),
    "count768": (counting, "How many blue squares and how many green triangles are there? Answer like: N squares, M triangles.",
                 ["3", "2"]),
    "board1536": (label_board, "What number follows TOTAL in the picture? Reply with the number only.", ["7351"]),
    "grid2048x1536": (grid_numbers, "The picture is a grid of numbered cells. Which number is in the red cell? Reply with the number only.",
                      ["12"]),
}


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    answers = {}
    for name, (fn, q, want) in CASES.items():
        fn().save(out / f"{name}.png")
        answers[name] = {"file": f"{name}.png", "question": q, "expect": want}
    (out / "answers.json").write_text(json.dumps(answers, indent=1))
    print(f"{len(answers)} pictures in {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "synth")
