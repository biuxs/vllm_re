"""Score saved HumanEval+ programs in a CPU process with EvalPlus."""

import argparse
import json
import math
from functools import cache
from hashlib import sha256
from importlib.metadata import distribution
from pathlib import Path

from evalplus.data import get_human_eval_plus, get_human_eval_plus_hash
from evalplus.eval import PASS, untrusted_check
from evalplus.gen.util import trusted_exec

TASK = "humaneval_plus_instruct"


@cache
def problems():
    return get_human_eval_plus()


@cache
def expected(task_id, split):
    problem = problems()[task_id]
    return trusted_exec(
        problem["prompt"] + problem["canonical_solution"],
        problem[f"{split}_input"],
        problem["entry_point"],
        record_time=True,
    )


@cache
def score(task_id, solution):
    problem = problems()[task_id]
    for split in ("base", "plus"):
        outputs, times = expected(task_id, split)
        status, _ = untrusted_check(
            "humaneval",
            solution,
            problem[f"{split}_input"],
            problem["entry_point"],
            outputs,
            problem["atol"],
            times,
            fast_check=True,
            min_time_limit=1.0,
            gt_time_limit_factor=4.0,
        )
        if status != PASS:
            return 0.0
    return 1.0


def rescore(report):
    rows = report["samples"][TASK]
    for row in rows:
        task_id = row["doc"]["task_id"]
        if row["doc"]["prompt"] != problems()[task_id]["prompt"]:
            raise ValueError(f"EvalPlus prompt differs for {task_id}")
        solution = row["filtered_resps"]
        while isinstance(solution, list):
            solution = solution[0]
        row["pass@1"] = score(task_id, solution)
        row["target"] = task_id
        row["target_hash"] = sha256(task_id.encode()).hexdigest()
    values = [row["pass@1"] for row in rows]
    mean = sum(values) / len(values)
    result = report["results"][TASK]
    result["pass@1,create_test"] = mean
    result["pass@1_stderr,create_test"] = (
        math.sqrt(sum((x - mean) ** 2 for x in values) / (len(values) * (len(values) - 1)))
        if len(values) > 1
        else "N/A"
    )
    package = distribution("evalplus")
    report["vllm_re"]["code_evaluation"] = {
        "evalplus": package.version,
        "source": json.loads(package.read_text("direct_url.json") or "null"),
        "dataset_md5": get_human_eval_plus_hash(),
        "scorer_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "min_time_limit": 1.0,
        "gt_time_limit_factor": 4.0,
        "base_and_plus": True,
    }
    report["configs"][TASK]["doc_to_target"] = "{{task_id}}"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="Destination when scoring one generation file")
    args = parser.parse_args()
    if args.out and len(args.reports) != 1:
        parser.error("--out requires one input report")
    for path in args.reports:
        report = rescore(json.loads(path.read_text()))
        target = args.out or path
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(target, report["results"][TASK]["pass@1,create_test"], flush=True)


if __name__ == "__main__":
    main()
