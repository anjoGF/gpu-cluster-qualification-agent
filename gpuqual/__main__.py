import argparse
import json
import math
from pathlib import Path
from datetime import datetime, timezone

def positive_int(value, field):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{field} must be a positive integer")
    return value

def plan(config):
    if config.get("platform") != "runpod":
        raise ValueError("Only the planned runpod provider is supported")
    gpus = config.get("gpu_types")
    if not isinstance(gpus, list) or len(gpus) != 2 or any(not isinstance(x, str) or not x.strip() for x in gpus) or gpus[0] == gpus[1]:
        raise ValueError("Specify two distinct GPU types")
    nodes = positive_int(config.get("nodes_per_environment"), "nodes_per_environment")
    per_node = positive_int(config.get("gpus_per_node"), "gpus_per_node")
    minutes = positive_int(config.get("max_minutes_per_environment"), "max_minutes_per_environment")
    repeats = positive_int(config.get("repeats"), "repeats")
    cap = config.get("max_total_gpu_hours")
    if type(cap) not in (int, float) or not math.isfinite(cap) or cap <= 0:
        raise ValueError("Set a positive maximum total GPU-hour cap")
    # Each environment's maximum includes all repeats. No currency estimate;
    # current rates and storage/other charges are unknown.
    hours = len(gpus) * nodes * per_node * minutes / 60
    if hours > cap:
        raise ValueError("Planned GPU-hours exceed configured cap")
    return {
        "status": "planned_not_executed", "provider": "runpod",
        "gpu_types": gpus, "nodes_per_environment": nodes,
        "gpus_per_node": per_node, "max_minutes_per_environment": minutes,
        "max_total_gpu_hours": cap, "planned_gpu_hours_upper_bound": hours,
        "repeats": repeats, "precision": config.get("precision"),
        "workload": config.get("workload"),
        "requires_operator_approval": True,
        "currency_cost": None,
        "provisioned": False,
    }

def demo(output: Path):
    # Do not overwrite an existing run. The fixture contains no metric values.
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "schema": "gpuqual-run/0.1", "run_id": "mock-local-demo",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "mock", "executed": False, "provider": None,
        "measurements": [],
        "publication_eligible": False,
        "note": "Offline fixture; no GPU, cloud, or API measurements."
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest

def inspect(path: Path):
    data = json.loads(path.read_text())
    # No live measurement schema or publication workflow implemented yet.
    # Fail closed even when the manifest claims that a measurement was real.
    return {
        "run_id": data.get("run_id"),
        "status": data.get("status"),
        "publication_eligible": False,
        "reason": "Publication is disabled in the offline scaffold. Implement and review measured evidence validation first."
    }

def cli():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    p = commands.add_parser("plan", help="Validate and print a dry-run comparison plan")
    p.add_argument("--config", required=True, type=Path)
    d = commands.add_parser("demo", help="Create explicitly labeled offline mock evidence")
    d.add_argument("--output", required=True, type=Path)
    i = commands.add_parser("inspect", help="Inspect run status; publishing stays disabled")
    i.add_argument("manifest", type=Path)
    args = root.parse_args()
    try:
        if args.command == "plan":
            result = plan(json.loads(args.config.read_text()))
        elif args.command == "demo":
            result = demo(args.output)
        else:
            result = inspect(args.manifest)
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        root.exit(2, f"error: {exc}\n")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    cli()
