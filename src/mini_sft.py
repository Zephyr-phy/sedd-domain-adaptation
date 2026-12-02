import argparse
import json
from pathlib import Path

import torch
from transformers import GPT2TokenizerFast

from load_model import load_model
import losses


def build_tiny_sft_texts():
    examples = [
        {
            "instruction": "Explain score entropy in one sentence.",
            "answer": "Score entropy trains a discrete diffusion model to predict denoising scores over token transitions."
        },
        {
            "instruction": "What is the role of the graph in SEDD?",
            "answer": "The graph defines how discrete tokens are corrupted during the forward process and how reverse denoising transitions are constructed."
        },
        {
            "instruction": "What is the role of the noise schedule?",
            "answer": "The noise schedule maps diffusion time to a noise level so the model can learn denoising at different corruption strengths."
        },
        {
            "instruction": "Why is SEDD different from autoregressive language modeling?",
            "answer": "SEDD models text generation as a discrete denoising process instead of predicting tokens strictly from left to right."
        },
        {
            "instruction": "What does supervised fine-tuning mean here?",
            "answer": "Supervised fine-tuning means continuing training on curated instruction and answer examples using the model's denoising objective."
        },
        {
            "instruction": "Why did we use WSL2 Ubuntu for this project?",
            "answer": "The official research environment depends on Linux-style CUDA and package behavior, so WSL2 Ubuntu is closer to the expected setup than native Windows."
        },
        {
            "instruction": "Why did FlashAttention need a fallback?",
            "answer": "FlashAttention could not be built in the local environment, so a PyTorch fallback was used to keep the model runnable."
        },
        {
            "instruction": "What is the baseline result?",
            "answer": "The baseline result shows that the official SEDD sampling pipeline can run locally before fine-tuning."
        },
        {
            "instruction": "Why is the baseline generation not instruction-following?",
            "answer": "The checkpoint is a base language model, not an instruction-tuned assistant, so unconditional samples can be noisy or incoherent."
        },
        {
            "instruction": "What is the purpose of mini_sft.py?",
            "answer": "The purpose is to create a minimal fine-tuning demonstration that reuses official SEDD components without the full distributed training pipeline."
        },
    ]

    texts = []
    for ex in examples:
        text = (
            "Instruction: " + ex["instruction"].strip() + "\n"
            "Answer: " + ex["answer"].strip() + "\n"
        )
        texts.append(text)
    return texts


def encode_fixed_length(tokenizer, texts, seq_len):
    all_ids = []
    eos = tokenizer.eos_token_id

    for text in texts:
        ids = tokenizer(text, return_attention_mask=False)["input_ids"]
        ids.append(eos)

        if len(ids) > seq_len:
            ids = ids[:seq_len]
        else:
            ids = ids + [eos] * (seq_len - len(ids))

        all_ids.append(ids)

    return torch.tensor(all_ids, dtype=torch.long)


def main():
    parser = argparse.ArgumentParser(description="Minimal SEDD SFT demo")
    parser.add_argument("--model_path", type=str, default="louaaron/sedd-small")
    parser.add_argument("--seq_len", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--out_dir", type=str, default=str(Path.home() / "SEDD-TakeHome" / "outputs" / "mini_sft"))
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading model, graph, and noise...")
    model, graph, noise = load_model(args.model_path, device)
    model.train()

    print("Loading GPT-2 tokenizer...")
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    print("Building tiny SFT dataset...")
    texts = build_tiny_sft_texts()
    input_ids = encode_fixed_length(tokenizer, texts, args.seq_len)

    print(f"Dataset examples: {len(input_ids)}")
    print(f"Sequence length: {args.seq_len}")
    print(f"Batch size: {args.batch_size}")
    print(f"Training steps: {args.steps}")

    loss_fn = losses.get_loss_fn(noise, graph, train=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    log_path = out_dir / "train_log.jsonl"

    for step in range(1, args.steps + 1):
        idx = torch.randint(0, input_ids.shape[0], (args.batch_size,))
        batch = input_ids[idx].to(device)

        optimizer.zero_grad(set_to_none=True)

        loss = loss_fn(model, batch).mean()

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        msg = {
            "step": step,
            "loss": float(loss.detach().cpu()),
            "seq_len": args.seq_len,
            "batch_size": args.batch_size,
            "lr": args.lr,
        }

        print(json.dumps(msg, ensure_ascii=False))

        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(msg, ensure_ascii=False) + "\n")

    print("Saving checkpoint...")
    ckpt_path = out_dir / "mini_sft_checkpoint.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_path": args.model_path,
            "seq_len": args.seq_len,
            "steps": args.steps,
            "lr": args.lr,
            "texts": texts,
        },
        ckpt_path,
    )

    try:
        hf_dir = out_dir / "hf_model"
        model.save_pretrained(hf_dir)
        tokenizer.save_pretrained(out_dir / "tokenizer")
        print(f"Saved Hugging Face style model to: {hf_dir}")
    except Exception as e:
        print(f"save_pretrained failed, but torch checkpoint was saved. Reason: {e}")

    print(f"Saved torch checkpoint to: {ckpt_path}")
    print("Mini SFT smoke test finished.")


if __name__ == "__main__":
    main()
