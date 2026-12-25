import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from spatial_rsi.simspace.generators.direction import SCENE_TYPES, generate
from spatial_rsi.simspace.reference_answers import reference_answer
from spatial_rsi.simspace.rendering import render
from spatial_rsi.simspace.transformations import TRANSFORMATIONS, applicable


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--draw", type=int, default=0)
    parser.add_argument("--output", default="outputs/simspace")
    args = parser.parse_args()
    output = Path(args.output) / f"draw_{args.draw}"
    rows = []
    for scene_type in SCENE_TYPES:
        scene = generate(np.random.default_rng(args.draw), scene_type)
        for name in applicable(scene):
            transformed = TRANSFORMATIONS[name](scene)
            question = transformed.question
            answer = reference_answer(transformed).value
            folder = output / scene_type.lower().replace(" ", "_") / name
            folder.mkdir(parents=True, exist_ok=True)
            for number, view in enumerate(render(transformed), 1):
                Image.fromarray(view.image).save(folder / f"frame_{number:03d}.png")
            rows.append(
                {
                    "scene_type": scene_type,
                    "transformation": name,
                    "question": question.text,
                    "options": question.options,
                    "reference_answer": answer,
                }
            )
            shown = question.options[answer] if question.options else answer
            print(f"{scene_type:<22} {name:<12} {shown:<12} {question.text}")
    with open(output / "reference_answers.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
