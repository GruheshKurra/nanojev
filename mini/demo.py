"""Pod-local inference example. No network listener or automatic deployment."""

import argparse
import io
import json
import platform
import resource
import statistics
import time
from pathlib import Path

from mini.protocol import RESULTS, checksum, require, verify_chain
from mini.run import budget, environment, execution_flags, guarded
from mini.supervisor import event


def request(limit=100, amount=75, reorder=False, neutral=False):
    labels = ["A", "B"] if neutral else ["approve", "review"]
    criteria = dict(
        zip(labels, ["Eligible. Process automatically.", "Ineligible. Send to a human."], strict=True)
    )
    if reorder:
        criteria = dict(reversed(list(criteria.items())))
    return (
        f"Requested refund in pounds = {amount if amount is not None else 'unknown'}.",
        {
            "action": {
                "type": "choice",
                "instructions": f"A refund qualifies when the amount is below {limit} pounds.",
                "criteria": criteria,
            }
        },
    )


def respond(model, qtok, state, questions, dev="cpu", threshold=None):
    from nanojev.predict import decide

    return decide(model, qtok.tokenizer, state, questions, qtok.max_len, dev, threshold, qtok=qtok)


def profile(model, qtok, dev, validation):
    """Use disjoint validation cases for quantisation, leaving final scores sealed."""
    import numpy as np
    import torch

    from mini.metrics import quality
    from nanojev.format import question_from_schema
    from nanojev.predict import predict_probs
    from nanojev.scoring import tie_order, typed_row

    state, schema = request()
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    result = {
        "state_bytes": buffer.tell(),
        "timings": {},
        "device": dev,
        "threads": torch.get_num_threads(),
        "hardware": torch.cuda.get_device_name()
        if dev == "cuda"
        else platform.processor() or platform.machine(),
    }
    for n in (1, 10, 50):
        batch = {str(i): schema["action"] for i in range(n)}

        calls = []

        def capture(_, args, calls=calls):
            calls.append(list(args[0].shape))

        def sample(batch=batch):
            if dev == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            respond(model, qtok, state, batch, dev)
            if dev == "cuda":
                torch.cuda.synchronize()
            return time.perf_counter() - start

        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        # Verify actual batched layout away from the timed samples.
        qtok._ids.cache_clear()
        first = sample()
        with model.register_forward_pre_hook(capture):
            sample()
        length = len(
            qtok.encode(question_from_schema("action", "request", "request", state, schema["action"]))[
                "input_ids"
            ]
        )
        require(len(calls) == 1 and calls[0][0] == n and calls[0][1] >= length, "unexpected inference layout")
        for _ in range(5):
            sample()
        times = [sample() for _ in range(30)]
        result["timings"][n] = {
            "uncached_s": first,
            "forward_calls": len(calls),
            "tokens_per_question": length,
            "padded_shape": calls[0],
            "p50_s": statistics.median(times),
            "p95_s": float(np.percentile(times, 95)),
            "questions_s": n / statistics.median(times),
            "peak_gpu_bytes": torch.cuda.max_memory_allocated() if dev == "cuda" else None,
            "process_high_water_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
    pred = predict_probs(model, qtok, validation, 16, dev)
    result["validation"] = quality([typed_row(q, p) for q, p in zip(validation, pred, strict=True)])
    result["validation_lengths"] = np.percentile(
        [len(qtok.encode(q)["input_ids"]) for q in validation], [50, 95, 100]
    ).tolist()
    return result, [max(tie_order(q), key=p.__getitem__) for q, p in zip(validation, pred, strict=True)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path, help="root of a verified study")
    p.add_argument("--interactive", action="store_true")
    p.add_argument(
        "--profile", type=Path, help="optional new private performance report after research validation"
    )
    p.add_argument("--deferral", action="store_true")
    execution_flags(p)
    args = p.parse_args()
    args.stage = "demo"
    require(not (args.profile and (args.deferral or args.interactive)), "profile is a separate mode")
    job = budget(args, None)
    print(json.dumps(job, indent=2))
    if not args.execute:
        return
    with guarded(args, args.study, job) as (common, _, _):
        event(args.study, **common, status="runtime", environment=environment())
        demonstrate(args)


def demonstrate(args):
    import torch

    from mini.data import inputs, tokenizer
    from nanojev.heads import load_decision_model
    from nanojev.scoring import require_cases
    from nanojev.utils import write_json

    through = "diagnostics" if args.deferral else "replication" if args.profile else "core"
    parents = verify_chain(args.study, through)
    core = args.study / "core"
    manifest = json.loads((core / "complete.json").read_text())
    cfg = manifest["inputs"]["study"]["config"]
    weights = core / "25M-1234" / "final.pt"
    require(checksum(weights) == manifest["outputs"]["25M-1234/final.pt"], "changed model")
    qtok = tokenizer(cfg)
    started = time.perf_counter()
    model = load_decision_model(weights).eval()
    load_seconds = time.perf_counter() - started
    if args.profile:
        require(
            args.profile.resolve() == args.profile
            and args.profile.parent == RESULTS / "profiles"
            and not args.profile.exists()
            and not args.profile.is_symlink()
            and args.profile.suffix == ".json",
            "review replication and choose a new output",
        )
        validation = inputs(args.study / "prepare", "val")
        require_cases(validation, 120)
        expected = json.loads((args.study / "prepare" / "split.json").read_text())["val"]
        require(sorted({q.case for q in validation}) == expected, "wrong validation cases")
        fp, choices = profile(model, qtok, "cpu", validation)
        quant = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        int8, other = profile(quant, qtok, "cpu", validation)
        gpu, _ = profile(model.cuda(), qtok, "cuda", validation)
        write_json(
            args.profile,
            {
                "study": args.study.name,
                "parents": parents,
                "model_sha256": checksum(weights),
                "cpu": fp,
                "int8": int8,
                "gpu_autocast": gpu,
                "load_seconds": load_seconds,
                "disagreement": sum(a != b for a, b in zip(choices, other, strict=True)) / len(other),
            },
        )
        return
    cutoff = None
    if args.deferral:
        path = args.study / "diagnostics"
        record = json.loads((path / "complete.json").read_text())
        require(
            checksum(path / "thresholds.json") == record["outputs"]["thresholds.json"], "unverified threshold"
        )
        thresholds = json.loads((path / "thresholds.json").read_text())
        require(
            thresholds["model_sha256"] == checksum(weights)
            and thresholds["data_sha256"] == parents["prepare"],
            "wrong threshold parent",
        )
        cutoff = thresholds["rules"]["cutoff"]
    options = {}
    while True:
        state, schema = request(**options)
        print(
            json.dumps(
                {
                    "state": state,
                    "questions": schema,
                    "result": respond(model, qtok, state, schema, threshold=cutoff),
                },
                indent=2,
            )
        )
        if not args.interactive:
            break
        line = input(
            'Enter JSON such as {"limit":50,"amount":null,"reorder":true,"neutral":true} or blank to exit\n'
        )
        if not line:
            break
        options = json.loads(line)


if __name__ == "__main__":
    main()
