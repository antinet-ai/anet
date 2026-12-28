"""Scores query and document pairs with a reranker's own PyTorch code at
float32, the reference anet's reranking is checked against (specs/0149,
RRK-11).

A cross-encoder (`*ForSequenceClassification` with one label) scores a pair
as the logistic function of its logit, as the publisher's model card does. A
Qwen3 reranker scores it as the probability of "yes" over "no" after its own
prompt, as its model card does. The scores are written as JSON beside the
pairs, one group per query, for the engine's comparison test.
"""

import argparse
import json
from pathlib import Path

import anet_checkpoint

# The hub library reads this setting when it is loaded (specs/0189 DVF-4).
anet_checkpoint.switch_hub_off()

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

QWEN_PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the "
    'Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
    "<|im_end|>\n<|im_start|>user\n"
)
QWEN_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
QWEN_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
CROSS_ENCODER_MAX_TOKENS = 512


def is_qwen_reranker(checkpoint: Path) -> bool:
    architectures = AutoConfig.from_pretrained(checkpoint).architectures or []
    return any(name.startswith("Qwen3") and "SequenceClassification" not in name for name in architectures)


def cross_encoder_scores(checkpoint: Path, pairs: list[tuple[str, str]]) -> list[float]:
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, dtype=torch.float32)
    model.eval()
    if model.config.num_labels != 1:
        raise ValueError(f"{checkpoint} has {model.config.num_labels} labels; a cross-encoder reranker has one")
    scores = []
    with torch.no_grad():
        for query, document in pairs:
            encoded = tokenizer(
                query,
                document,
                truncation=True,
                max_length=CROSS_ENCODER_MAX_TOKENS,
                return_tensors="pt",
            )
            logit = model(**encoded).logits[0, 0]
            scores.append(torch.sigmoid(logit).item())
    return scores


def qwen_scores(checkpoint: Path, pairs: list[tuple[str, str]]) -> list[float]:
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.float32)
    model.eval()
    yes = tokenizer.convert_tokens_to_ids("yes")
    no = tokenizer.convert_tokens_to_ids("no")
    prefix = tokenizer.encode(QWEN_PREFIX, add_special_tokens=False)
    suffix = tokenizer.encode(QWEN_SUFFIX, add_special_tokens=False)
    scores = []
    with torch.no_grad():
        for query, document in pairs:
            body = f"<Instruct>: {QWEN_INSTRUCTION}\n<Query>: {query}\n<Document>: {document}"
            ids = prefix + tokenizer.encode(body, add_special_tokens=False) + suffix
            logits = model(input_ids=torch.tensor([ids])).logits[0, -1]
            pair = torch.stack([logits[no], logits[yes]])
            scores.append(torch.softmax(pair, dim=0)[1].item())
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", type=Path, help="the publisher's checkpoint directory")
    parser.add_argument("output", type=Path, help="where the reference JSON is written")
    parser.add_argument("--pairs", type=Path, default=Path(__file__).with_name("pairs.json"))
    arguments = parser.parse_args()
    anet_checkpoint.refuse_unsafe_checkpoint(arguments.checkpoint)

    groups = json.loads(arguments.pairs.read_text(encoding="utf-8"))["groups"]
    pairs = [(group["query"], document) for group in groups for document in group["documents"]]
    if is_qwen_reranker(arguments.checkpoint):
        scores = qwen_scores(arguments.checkpoint, pairs)
    else:
        scores = cross_encoder_scores(arguments.checkpoint, pairs)

    scored = iter(scores)
    reference = {
        "checkpoint": arguments.checkpoint.name,
        "groups": [
            {
                "query": group["query"],
                "documents": group["documents"],
                "scores": [next(scored) for _ in group["documents"]],
            }
            for group in groups
        ],
    }
    arguments.output.write_text(json.dumps(reference, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {len(pairs)} reference scores to {arguments.output}")


if __name__ == "__main__":
    main()
