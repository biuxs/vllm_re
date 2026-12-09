"""Compare task scores and paired failures against the BF16 run."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta, binomtest

from bench.quantization.common import OUT


def samples(report):
    groups = {}
    for task, rows in report["samples"].items():
        for row in rows:
            for metric, value in row.items():
                if (
                    metric not in ("acc", "acc_norm", "exact_match", "pass@1")
                    and not metric.isdigit()
                ):
                    continue
                if isinstance(value, (int, float)) and 0 <= value <= 1:
                    key = (task, row["filter"], metric)
                    groups.setdefault(key, {})[row["doc_hash"]] = (
                        value,
                        row["prompt_hash"],
                        row["target_hash"],
                    )
    return groups


def compare(reference, candidate, budget):
    left_meta, right_meta = reference["vllm_re"], candidate["vllm_re"]
    for field in ("context_len", "max_tokens", "plain", "fewshot", "lengths"):
        if left_meta["config"][field] != right_meta["config"][field]:
            raise ValueError(f"Evaluation setting differs: {field}")
    if left_meta["lm_eval"] != right_meta["lm_eval"]:
        raise ValueError("lm-evaluation-harness versions differ")
    for report in (reference, candidate):
        metadata = report["vllm_re"]
        if "humaneval_plus_instruct" in report["samples"] and not metadata.get("code_evaluation"):
            raise ValueError("HumanEval+ programs have not been scored with EvalPlus")
    if left_meta.get("code_evaluation") != right_meta.get("code_evaluation"):
        raise ValueError("Code evaluation protocols differ")
    left, right = samples(reference), samples(candidate)
    if left.keys() != right.keys():
        raise ValueError("Task, filter and metric sets differ")
    result = []
    rng = np.random.default_rng(17)
    for key, rows in left.items():
        other = right[key]
        if rows.keys() != other.keys() or any(rows[k][1:] != other[k][1:] for k in rows):
            raise ValueError(f"Inputs or targets differ for {key}")
        a = np.array([rows[k][0] for k in rows])
        b = np.array([other[k][0] for k in rows])
        delta = b - a
        bootstrap = [rng.choice(delta, size=len(delta), replace=True).mean() for _ in range(2000)]
        row = {
            "task": key[0],
            "filter": key[1],
            "metric": key[2],
            "n": len(a),
            "baseline": a.mean(),
            "candidate": b.mean(),
            "delta": delta.mean(),
            "paired_delta_95ci": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        }
        if np.isin(a, [0, 1]).all() and np.isin(b, [0, 1]).all():
            lost, gained = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
            upper = float(beta.ppf(0.95, lost + 1, len(a) - lost)) if lost < len(a) else 1.0
            lower = float(beta.ppf(0.05, lost, len(a) - lost + 1)) if lost else 0.0
            row.update(
                lost=lost,
                gained=gained,
                loss_rate_95_upper=upper,
                mcnemar_exact_p=binomtest(lost, lost + gained, 0.5).pvalue
                if lost + gained
                else 1.0,
                gate="pass" if upper <= budget else "fail" if lower > budget else "inconclusive",
                regressions=[k for k in rows if rows[k][0] == 1 and other[k][0] == 0],
            )
        result.append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument(
        "--candidates", nargs="+", required=True, help="name=path to each harness JSON"
    )
    parser.add_argument(
        "--max-loss",
        type=float,
        default=0.01,
        help="Lost baseline-correct items divided by all paired items; illustrative budget",
    )
    parser.add_argument("--out", type=Path, default=OUT / "quality.json")
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text())
    report = {
        "baseline": str(args.baseline),
        "max_loss": args.max_loss,
        "gate": "one-sided 95% Clopper-Pearson bound on baseline-correct to candidate-wrong events, divided by all paired samples",
        "candidates": {},
    }
    for item in args.candidates:
        name, path = item.split("=", 1)
        data = json.loads(Path(path).read_text())
        rows = compare(baseline, data, args.max_loss)
        report["candidates"][name] = {
            "path": path,
            "paired": rows,
            "aggregate": data["results"],
            "observations": data["vllm_re"]["observations"],
        }
        for row in rows:
            print(
                name,
                row["task"],
                row["filter"],
                row["metric"],
                row["n"],
                round(row["baseline"] * 100, 2),
                round(row["candidate"] * 100, 2),
                row.get("lost"),
                row.get("gate"),
                flush=True,
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
