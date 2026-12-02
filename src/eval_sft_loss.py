import argparse
import json
from pathlib import Path

import torch
from transformers import GPT2TokenizerFast

from load_model import load_model
import losses
from mini_sft import build_tiny_sft_texts, encode_fixed_length


def main():
    parser = argparse.ArgumentParser(description="Evaluate average SEDD loss on tiny SFT data")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--seq_len", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--out_json", type=str, default="")
    args = parser.parse_args()

    model_path = str(Path(args.model_path).expanduser())
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    print(f"Loading model from: {model_path}")
    model, graph, noise = load_model(model_path, device)
    model.eval()

    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    texts = build_tiny_sft_texts()
    input_ids = encode_fixed_length(tokenizer, texts, args.seq_len)

    loss_fn = losses.get_loss_fn(noise, graph, train=False)

    values = []
    with torch.no_grad():
        for i in range(args.repeats):
            idx = torch.randint(0, input_ids.shape[0], (args.batch_size,))
            batch = input_ids[idx].to(device)
            loss = loss_fn(model, batch).mean()
            values.append(float(loss.detach().cpu()))

    result = {
        "model_path": model_path,
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "repeats": args.repeats,
        "mean_loss": sum(values) / len(values),
        "min_loss": min(values),
        "max_loss": max(values),
        "loss_values": values,
    }

    print("RESULT_JSON:")
    print(json.dumps(result, indent=2))

    if args.out_json:
        out_path = Path(args.out_json).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Saved evaluation JSON to: {out_path}")


if __name__ == "__main__":
    main()
