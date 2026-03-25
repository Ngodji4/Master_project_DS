import argparse
from importlib import import_module

from paths import ensure_project_dirs


TASK_REGISTRY = {
    "prepare_dr": "src.data.prepare_dr:main",
    "split_dr": "src.data.split_dr:main",
    "prepare_ava": "src.data.prepare_ava:main",
    "label_processing": "src.data.label_processing:main",
    "train_ce": "src.training.train_ce:main",
    "train_cdw_ce": "src.training.train_cdw_ce:main",
    "train_mse": "src.training.train_mse:main",
    "train_coral": "src.training.train_coral:main",
    "train_weighted_kappa": "src.training.train_weighted_kappa:main",
    "evaluate": "src.evaluation.evaluate:main",
    "aggregate_results": "src.analysis.aggregate_results:main",
    "extract_embeddings": "src.analysis.extract_embeddings:main",
    "gradcam_comparison": "src.analysis.gradcam_comparison:main",
    "qualitative_examples": "src.analysis.qualitative_examples:main",
    "umap_analysis": "src.analysis.umap_analysis:main",
    "silhouette_analysis": "src.analysis.silhouette_analysis:main",
}


def load_task_main(task_name):
    module_name, function_name = TASK_REGISTRY[task_name].split(":")
    module = import_module(module_name)
    return getattr(module, function_name)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Central entry point for the ordinal modeling project.")
    parser.add_argument("--task", required=True, choices=sorted(TASK_REGISTRY))
    return parser.parse_known_args(argv)


def main(argv=None):
    ensure_project_dirs()
    args, remaining = parse_args(argv)
    task_main = load_task_main(args.task)
    task_main(remaining)


if __name__ == "__main__":
    main()
