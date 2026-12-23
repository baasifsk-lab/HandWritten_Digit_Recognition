"""Recognise a handwritten digit in an image, using the model from train.py."""
import argparse

import numpy as np
from PIL import Image, ImageOps
from tensorflow import keras


def prepare(path):
    """Convert an image to MNIST style: a centred white digit on black, 28x28."""
    img = Image.open(path).convert("RGBA")
    background = Image.new("RGBA", img.size, "white")
    img = Image.alpha_composite(background, img).convert("L")

    # A light background means dark ink, so invert
    pixels = np.array(img)
    border = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]])
    if np.median(border) > 127:
        img = ImageOps.invert(img)

    img = ImageOps.autocontrast(img)
    img = img.point(lambda p: p if p > 60 else 0)  # remove faint background noise
    box = img.getbbox()
    if box is None:
        raise SystemExit("No digit found in the image.")

    digit = img.crop(box)
    digit.thumbnail((20, 20))
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(digit, ((28 - digit.width) // 2, (28 - digit.height) // 2))
    return np.array(canvas, dtype="float32")[None] / 255


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="photo or drawing of a single digit")
    args = parser.parse_args()

    model = keras.models.load_model("model.keras")
    probs = model.predict(prepare(args.image), verbose=0)[0]
    print(f"Predicted digit: {probs.argmax()} (model score {probs.max():.1%})")


if __name__ == "__main__":
    main()
