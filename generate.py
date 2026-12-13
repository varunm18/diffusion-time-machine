"""Text-to-image starting point of the project: one Stable Diffusion 1.5 image of a "historical" landmark.

The first experiment, before the multi-view method; kept for reference. It downloads the model from the
Hugging Face Hub on first use and needs a GPU (or patience on CPU).

    python generate.py "A realistic historical photograph of the Eiffel Tower in winter, 1889" --output out.png
"""
import argparse

import torch
from diffusers import StableDiffusionPipeline


MODEL_ID = "runwayml/stable-diffusion-v1-5"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "prompt",
        nargs="?",
        default=(
            "A historical photograph of a famous landmark before its destruction, "
            "documentary style, realistic architecture, natural daylight"
        ),
    )
    parser.add_argument("--output", default="generated.png")
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    pipe = StableDiffusionPipeline.from_pretrained(MODEL_ID)
    pipe = pipe.to(device)

    image = pipe(args.prompt).images[0]
    image.save(args.output)
    print(f"Saved image to {args.output}")


if __name__ == "__main__":
    main()