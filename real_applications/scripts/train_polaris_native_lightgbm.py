"""Tune a feature-only Polaris baseline on 2024 and validate on 2025."""

import argparse
from collections import defaultdict
from datetime import date
import json
import logging
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import yaml

from .select_polaris_logs import file_sha256


LOGGER = logging.getLogger(__name__)
MODULES = ("POSIX", "MPI-IO", "STDIO")


def job_id(relative_path: str) -> str:
    return Path(relative_path).name.split("-", 1)[0]


def job_instance_ids(records: list[dict]) -> list[str]:
    dates_by_id: dict[str, set[date]] = defaultdict(set)
    keys = []
    for record in records:
        parts = Path(record["relative_path"]).parts
        if len(parts) != 4 or parts[0] != record["year"]:
            raise ValueError(f"invalid dated log path: {record['relative_path']}")
        day = date(*(int(value) for value in parts[:3]))
        key = job_id(record["relative_path"])
        dates_by_id[key].add(day)
        keys.append((key, day))
    group_by_day = {}
    for key, days in dates_by_id.items():
        previous = None
        start = None
        for day in sorted(days):
            if previous is None or (day - previous).days > 7:
                start = day
            group_by_day[key, day] = f"{key}@{start.isoformat()}"
            previous = day
    return [group_by_day[key] for key in keys]


def cohort_indices(records: list[dict], selected_indices: np.ndarray,
                   targets: np.ndarray, module: str) -> tuple[np.ndarray, np.ndarray, dict]:
    if module not in MODULES:
        raise ValueError(f"unknown target module: {module}")
    column = MODULES.index(module)
    train = []
    validation = []
    instances = job_instance_ids(records)
    years_by_instance: dict[str, set[str]] = defaultdict(set)
    for record, instance in zip(records, instances):
        years_by_instance[instance].add(record["year"])
    excluded_train = []
    excluded_validation = []
    for row, index in enumerate(selected_indices):
        record = records[int(index)]
        if record["status"] != "parsed" or record["selected_index"] != int(index):
            raise ValueError(f"row {row} does not match source record {index}")
        year = record["year"]
        if year not in ("2024", "2025", "2026"):
            raise ValueError(f"unexpected year: {year}")
        if not np.isfinite(targets[row, column]):
            continue
        if year == "2024":
            (excluded_train if "2025" in years_by_instance[instances[int(index)]]
             else train).append(row)
        elif year == "2025":
            (excluded_validation if "2026" in years_by_instance[instances[int(index)]]
             else validation).append(row)
    if not train or not validation:
        raise ValueError("target cohort has no eligible 2024 or 2025 rows")
    if {instances[int(selected_indices[row])] for row in train} & {
            instances[int(selected_indices[row])] for row in validation}:
        raise ValueError("train and validation share a job instance")
    audit = {"job_instance_rule": "same_filename_id_with_at_most_7_day_gap",
             "cross_year_instances": {key: sorted(years)
                                      for key, years in years_by_instance.items()
                                      if len(years) > 1},
             "excluded_eligible_2024_boundary_rows": len(excluded_train),
             "excluded_eligible_2025_boundary_rows": len(excluded_validation)}
    return (np.asarray(train, dtype=np.int64),
            np.asarray(validation, dtype=np.int64), audit)


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    error = actual.astype(np.float64) - predicted.astype(np.float64)
    return float(np.sqrt(np.mean(error * error)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-dir", type=Path, required=True)
    parser.add_argument("--module", choices=MODULES, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.output_dir.exists() or args.workers < 1:
        parser.error("invalid output path or worker count")
    source = args.native_dir / "features_targets.npz"
    records_path = args.native_dir / "records.json"
    with np.load(source) as data:
        features = data["features"]
        targets = data["targets"]
        selected_indices = data["selected_indices"]
        names = [str(name) for name in data["feature_names"]]
        modules = tuple(str(name) for name in data["module_names"])
    records = json.loads(records_path.read_text())
    config = yaml.safe_load(args.config.read_text())
    if (modules != MODULES or features.shape != (len(selected_indices), len(names))
            or targets.shape != (len(selected_indices), len(MODULES))
            or not np.isfinite(features).all() or np.isinf(targets).any()
            or len(set(selected_indices.tolist())) != len(selected_indices)):
        raise ValueError("native arrays or feature order are invalid")
    train, val, split_audit = cohort_indices(records, selected_indices, targets,
                                             args.module)
    column = MODULES.index(args.module)
    x_train, y_train = features[train], targets[train, column]
    x_val, y_val = features[val], targets[val, column]
    if not np.isfinite(y_train).all() or not np.isfinite(y_val).all():
        raise ValueError("nonfinite training or validation target")
    seed = int(config["seed"])
    rng = np.random.RandomState(seed)
    trials = []
    best_model = None
    best_val_rmse = float("inf")
    for trial in range(int(config["trials"])):
        params = {key: values[int(rng.randint(len(values)))]
                  for key, values in config["search"].items()}
        model = lgb.LGBMRegressor(objective="regression", random_state=seed,
                                  n_jobs=args.workers, verbosity=-1, **params)
        model.fit(x_train, y_train, feature_name=names,
                  eval_set=[(x_val, y_val)], eval_metric="rmse",
                  callbacks=[lgb.early_stopping(int(config["early_stopping_rounds"]),
                                                first_metric_only=True, verbose=False)])
        prediction = np.asarray(model.predict(x_val), dtype=np.float64)
        error = rmse(y_val, prediction)
        trials.append({"trial": trial + 1, "params": params,
                       "best_iteration": int(model.best_iteration_), "val_rmse": error})
        LOGGER.info("trial %d/%d validation RMSE %.8f", trial + 1, config["trials"], error)
        if error < best_val_rmse:
            best_model, best_val_rmse = model, error
    if best_model is None or not np.isfinite(best_val_rmse):
        raise ValueError("LightGBM search produced no finite validation model")
    predicted = np.asarray(best_model.predict(x_val), dtype=np.float64)
    if not np.isfinite(predicted).all():
        raise ValueError("nonfinite validation prediction")
    instances = job_instance_ids(records)
    train_jobs = {instances[int(selected_indices[row])] for row in train}
    val_jobs = {instances[int(selected_indices[row])] for row in val}
    summary = {"module": args.module, "train_year": "2024", "validation_year": "2025",
               "train_rows": len(train), "validation_rows": len(val),
               "train_jobs": len(train_jobs), "validation_jobs": len(val_jobs),
               "split_audit": split_audit,
               "feature_count": len(names), "best_val_rmse": best_val_rmse,
               "best_iteration": int(best_model.best_iteration_), "trials": trials,
               "native_npz_sha256": file_sha256(source),
               "native_records_sha256": file_sha256(records_path),
               "config_sha256": file_sha256(args.config),
               "script_sha256": file_sha256(Path(__file__)),
               "lightgbm_version": lgb.__version__}
    args.output_dir.mkdir(parents=True)
    joblib.dump(best_model, args.output_dir / "best_model.joblib")
    np.savez_compressed(args.output_dir / "validation_predictions.npz",
                        selected_indices=selected_indices[val], actual=y_val,
                        predicted=predicted)
    np.savez_compressed(args.output_dir / "fit_indices.npz",
                        train=selected_indices[train], validation=selected_indices[val])
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2,
                                                               allow_nan=False) + "\n")
    LOGGER.info("module=%s train=%d validation=%d best RMSE %.8f", args.module,
                len(train), len(val), best_val_rmse)


if __name__ == "__main__":
    main()
