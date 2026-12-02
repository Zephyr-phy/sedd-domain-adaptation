import argparse
import json
import shutil
from pathlib import Path

import torch
from transformers import GPT2TokenizerFast

from load_model import load_model
import losses


def build_domain_sft_texts():
    """Small domain-specific SFT set for SEDD / discrete diffusion explanation."""
    return [
        "Score entropy is a training objective for discrete diffusion models. It estimates how a denoising model should reverse a noisy discrete process.",
        "In a discrete diffusion language model, text tokens are gradually corrupted and the model learns to reconstruct clean token states from noisy inputs.",
        "The graph structure defines which token transitions are allowed during the forward noising process and the reverse denoising process.",
        "A noise schedule controls how strongly the original token sequence is perturbed at different diffusion times.",
        "The SEDD model combines a transformer score network with a discrete noising graph and a score entropy loss.",
        "Unlike autoregressive language models, discrete diffusion models generate text through iterative denoising rather than left-to-right next token prediction.",
        "Conditional generation can guide the reverse process by fixing a prefix or suffix and sampling the missing middle text.",
        "Domain supervised fine tuning adapts the model toward technical language about score entropy, discrete graphs, noising schedules, and denoising.",
        "A lower evaluation loss on held out domain prompts suggests that the fine tuned model better matches the target technical distribution.",
        "Generation quality cannot be judged by loss alone, because fluent text may still drift away from the intended discrete diffusion topic.",
        "Reward guided sampling ranks multiple generated candidates using a simple reward function based on keyword coverage and off topic penalties.",
        "The reward function is not a full reinforcement learning algorithm, but it approximates preference optimization at inference time.",
        "The ablation study compares the baseline SEDD model, a small SFT model, a domain SFT model, and reward guided generation.",
        "Training step ablation tests whether more fine tuning improves domain alignment or causes overfitting on a small synthetic dataset.",
        "The model may overfit when the dataset is small and the training loss decreases without a clear improvement in generation coherence.",
        "A useful evaluation includes mean score entropy loss, minimum loss, maximum loss, domain keyword hits, repetition ratio, and symbol ratio.",
        "Discrete diffusion language models are useful because they can support non autoregressive generation and flexible infilling constraints.",
        "The reverse diffusion process repeatedly denoises a token sequence until it reaches a clean sample from the learned distribution.",
        "The score network predicts information about how probability mass should move over the discrete token graph.",
        "Score entropy training avoids directly computing an intractable normalizing constant and provides a practical discrete training objective.",
        "This project implements a lightweight supervised adaptation pipeline for a SEDD language model under limited compute.",
        "The experiment demonstrates model loading, tokenization, domain dataset construction, fine tuning, sampling, conditional sampling, and evaluation.",
        "The main limitation is that the dataset is intentionally tiny, so the generated text can still contain semantic drift and local grammatical errors.",
        "The innovation is to combine domain SFT, training step ablation, conditional prompting, reward guided reranking, and simple generation diagnostics.",
        "For the final demo, the system should show the baseline output, the fine tuned output, the conditional output, and the reward selected output.",
        "A good interview explanation should emphasize the engineering pipeline, the rollback design, and the reason why loss and generation metrics differ.",
        "The graph based noising process is central to discrete diffusion, because every corruption step must remain inside the finite token vocabulary.",
        "Sampling temperature, diffusion steps, and conditioning strength can all affect whether the final text stays on the intended topic.",
        "A small learning rate is safer for short domain fine tuning because it reduces the risk of damaging the pretrained model distribution.",
        "Longer SFT runs should be evaluated carefully because lower loss may not always imply better semantic coherence.",
        "A reward guided stage can be used after SFT to select candidates with higher domain relevance without changing the model weights.",
        "The complete system is a compact experimental framework for analysing and improving a discrete diffusion language model."
    ]


def encode_fixed_length(tokenizer, texts, seq_len):
    eos = tokenizer.eos_token_id
    encoded = []
    for text in texts:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        ids = ids[: seq_len - 1] + [eos]
        if len(ids) < seq_len:
            ids = ids + [eos] * (seq_len - len(ids))
        encoded.append(ids)
    return torch.tensor(encoded, dtype=torch.long)


def save_model(model, tokenizer, out_dir):
    out_dir = Path(out_dir)
    hf_dir = out_dir / "hf_model"
    tok_dir = out_dir / "tokenizer"
    hf_dir.mkdir(parents=True, exist_ok=True)
    tok_dir.mkdir(parents=True, exist_ok=True)

    model_to_save = model.module if hasattr(model, "module") else model
    model_to_save.save_pretrained(str(hf_dir))
    tokenizer.save_pretrained(str(tok_dir))

    torch.save(
        {
            "model_state_dict": model_to_save.state_dict(),
            "note": "domain_sft_v2_ablation checkpoint",
        },
        out_dir / "domain_sft_v2_ablation_checkpoint.pt",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, default="louaaron/sedd-small")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seq_len", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir).expanduser()
    if out_dir.exists():
        backup = out_dir.with_name(out_dir.name + "_old_before_rerun")
        if backup.exists():
            shutil.rmtree(backup)
        shutil.move(str(out_dir), str(backup))
        print(f"Existing output moved to: {backup}")

    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Loading model, graph, and noise...")
    print("device:", device)

    model, graph, noise = load_model(args.base_model, device)
    model.train()

    print("Loading GPT-2 tokenizer...")
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")

    texts = build_domain_sft_texts()
    input_ids = encode_fixed_length(tokenizer, texts, args.seq_len)

    print("Dataset examples:", len(texts))
    print("Sequence length:", args.seq_len)
    print("Batch size:", args.batch_size)
    print("Training steps:", args.steps)
    print("Learning rate:", args.lr)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = losses.get_loss_fn(noise, graph, train=True)

    log_path = out_dir / "train_log.jsonl"

    for step in range(1, args.steps + 1):
        idx = torch.randint(0, input_ids.shape[0], (args.batch_size,))
        batch = input_ids[idx].to(device)

        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model, batch)
        loss = loss.mean()

        if not torch.isfinite(loss):
            print(f"Non-finite loss at step {step}: {loss.item()}")
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        row = {
            "step": step,
            "loss": float(loss.item()),
            "seq_len": args.seq_len,
            "batch_size": args.batch_size,
            "lr": args.lr,
        }

        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

        if step == 1 or step % 10 == 0 or step == args.steps:
            print(row)

    print("Saving checkpoint...")
    save_model(model, tokenizer, out_dir)

    readme = out_dir / "README.md"
    readme.write_text(
        "# Domain SFT V2 300-step Ablation\n\n"
        f"- base_model: `{args.base_model}`\n"
        f"- steps: `{args.steps}`\n"
        f"- seq_len: `{args.seq_len}`\n"
        f"- batch_size: `{args.batch_size}`\n"
        f"- lr: `{args.lr}`\n"
        f"- dataset_examples: `{len(texts)}`\n\n"
        "This run is saved separately from the original `domain_sft_v2` folder, "
        "so the previous successful model remains available as a rollback point.\n",
        encoding="utf-8",
    )

    print("Domain SFT ablation finished.")
    print(f"Saved model to: {out_dir}")
    print(f"Saved HF model to: {out_dir / 'hf_model'}")
    print(f"Saved train log to: {log_path}")


if __name__ == "__main__":
    main()
