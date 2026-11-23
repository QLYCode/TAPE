"""Build frozen CLIP textual anchors for the 21 Pascal VOC classes."""
import argparse
import torch
from transformers import CLIPTextModelWithProjection, CLIPTokenizer


VOC_DESCRIPTIONS = [
    "background and unlabeled scene regions",
    "an airplane with wings, fuselage, and tail",
    "a bicycle with two wheels, frame, and handlebars",
    "a bird with head, wings, body, and tail",
    "a boat or watercraft floating on water",
    "a bottle with a narrow neck and wider body",
    "a bus, a large road vehicle carrying passengers",
    "a car, a four-wheeled passenger road vehicle",
    "a domestic cat with head, body, legs, and tail",
    "a chair with seat, backrest, and supporting legs",
    "a cow with head, torso, four legs, and tail",
    "a dining table with a flat top and supporting legs",
    "a domestic dog with head, body, legs, and tail",
    "a horse with head, torso, four legs, and tail",
    "a motorcycle with two wheels, engine, and handlebars",
    "a person with head, torso, arms, and legs",
    "a potted plant with leaves growing from a container",
    "a sheep with a woolly body, head, and four legs",
    "a sofa with a padded seat, back, and armrests",
    "a train with connected rail cars running on tracks",
    "a television monitor with a rectangular display and frame",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='openai/clip-vit-base-patch32')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    tokenizer = CLIPTokenizer.from_pretrained(args.model, local_files_only=True)
    model = CLIPTextModelWithProjection.from_pretrained(args.model, local_files_only=True).eval()
    prompts = [f"a semantic segmentation region depicting {x}" for x in VOC_DESCRIPTIONS]
    batch = tokenizer(prompts, padding=True, truncation=True, return_tensors='pt')
    with torch.no_grad():
        embeddings = model(**batch).text_embeds
        embeddings = torch.nn.functional.normalize(embeddings.float(), dim=-1)
    torch.save({'embeddings': embeddings, 'prompts': prompts, 'encoder': args.model}, args.out)
    print(f"saved {tuple(embeddings.shape)} anchors to {args.out}")


if __name__ == '__main__':
    main()
