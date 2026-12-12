import glob
import os
import re
import shutil
from typing import Dict, Any, Sequence

import pandas as pd
import torch

from data_processing.data_loader import build_loaders
from models.model_utils import extract_embeddings, load_trained_model
from utils.benchmark_metrics import evaluate_knn, evaluate_linear_classifier, \
    compute_auroc, umap_visualization, pca_visualization, run_finetune, \
    evaluate_xgboost, effective_k, rare_class_count
from utils.utils import get_benchmark_dir, get_class_weights, \
    make_subset, setup_logger, get_checkpoint_dir, log_subset
from utils.results_io import metric_row, save_rows, scalar_summary
from utils.embedding_cache import get_embeddings
from utils.benchmark_metrics import plot_confusion_matrix

ALL_PROTOCOLS = ("knn", "lin_probe", "xgboost", "finetune")


def benchmark(
        h_params: Dict[str, Any],
        data_info: Dict[str, Any],
        run_time: str,
        fractions,
        protocols: Sequence[str] = ALL_PROTOCOLS,
        eval_split: str = "test",
        last_ckpt=False,
        qualitative: bool = True,
        cache: bool = True,
        cache_dir: str = None,
):
    """Label-efficiency benchmark of one trained checkpoint."""
    protocols = tuple(protocols)
    unknown = set(protocols) - set(ALL_PROTOCOLS)
    if unknown:
        raise ValueError(f"unknown protocol(s): {sorted(unknown)}")
    if eval_split not in ("val", "test"):
        raise ValueError(f"eval_split must be 'val' or 'test', got {eval_split!r}")
    if eval_split == "val" and "finetune" in protocols:
        print("\n[WARNING] eval_split='val' with the finetune protocol: "
              "fine-tuning early-stops on val, so the reported val score is "
              "the selection score, not a held-out one.\n")

    print(
        f"\n============== BENCHMARK ================= \n\n"
        f"Dataset:      {data_info['dataset']} \n"
        f"Model:        {h_params['model'].__name__} \n"
        f"Backbone:     {h_params['backbone'].__name__} \n"
        f"Init Type:    {h_params['init_type']} \n"
        f"Seed:         {h_params['seed']} \n"
        f"Protocols:    {', '.join(protocols)} \n"
        f"Eval split:   {eval_split} \n\n"
        f"=========================================\n"
    )

    # Paths for the run-level CSV. Captured BEFORE the fraction loop so the
    # results file does not end up inside the last fraction's folder.
    run_folder, run_root = get_benchmark_dir(data_info, h_params, run_time)

    # get data and data loaders
    if data_info["dataset"] in ["RBC_Dataset", "Immuno_Synapses"]:
        data_path = data_info["data_dir"]
    else:
        data_path = None

    loaders, data_info = build_loaders(h_params, data_info, eval=True)

    print(f"\nWandb setup...")
    logger = setup_logger(h_params, data_info, run_time, eval=True)

    # ================= Qualitative Analysis (no fractions) =====================

    if h_params["model"].__name__ == "Supervised":
        _, class_weights = get_class_weights(loaders["train"].dataset, subset_indices=None)
    else:
        class_weights = None

    trained_model, ckpt_path = load_trained_model(
        h_params, data_info, class_weights, last_ckpt=last_ckpt)
    print(f"Loaded model from: {ckpt_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if qualitative:
        print(f"\nExtract embeddings....\n")
        feats_eval, labs_eval, experiments = get_embeddings(
            extract_embeddings, trained_model, loaders[eval_split], device,
            ckpt_path=ckpt_path, split=eval_split,
            cache=cache, cache_dir=cache_dir)

        umap_path = umap_visualization(
            data_info, h_params, run_root, feats_eval, labs_eval, experiments
        )
        print(f"UMAP visualization at: {umap_path}")

        pca_path = pca_visualization(
            data_info, h_params, run_root, feats_eval, labs_eval, experiments
        )
        print(f"PCA visualization at: {pca_path}")

    # ======================== Quantitative eval / Label efficient ================
    rows = []
    class_names = data_info["classes"]
    n_classes = len(class_names)

    def record(metric, metrics, labs_eval, probs=None, folder=None, root=None):
        """Append one uniform row and, if probabilities are given, a confusion matrix."""
        rows.append(metric_row(run_time, h_params, data_info, metric, metrics, class_names))
        if probs is not None and qualitative:
            cm_path = os.path.join(folder, f"{root}-{metric}-cm")
            plot_confusion_matrix(
                labs_eval, probs.argmax(axis=1), class_names, cm_path,
                title=f"{h_params['model'].__name__} · {metric} · "
                      f"{h_params['fraction']}% · seed {h_params['seed']}")
        print(f"{metric} - Metrics: \n{metrics}")

    for fraction in fractions:
        h_params.update({"fraction": fraction})
        if h_params["model"].__name__ == "Supervised" and fraction != 100:
            continue

        print(f"\n\n ========================== {h_params['fraction']} "
              f"========================== \n\n")
        benchm_folder, path_root = get_benchmark_dir(data_info, h_params, run_time)

        if data_info["dataset"] == "Immuno_Synapses":
            loaders, data_info = build_loaders(h_params, data_info, eval=True)

        # get subset / fraction of labeled data.
        if h_params["fraction"] < 100:
            train_dataset, train_indices = make_subset(
                loaders["train"].dataset, h_params["fraction"], h_params["seed"])
            n_train_labels = log_subset(loaders["train"].dataset, train_indices,
                                        data_info, h_params, "train", class_names)
            val_dataset, val_indices = make_subset(
                loaders["val"].dataset, h_params["fraction"], h_params["seed"])
            n_val_labels = log_subset(loaders["val"].dataset, val_indices,
                                      data_info, h_params, "val", class_names)
        else:
            train_dataset = loaders["train"].dataset
            train_indices = None
            n_train_labels = len(train_dataset)
            val_dataset = loaders["val"].dataset
            val_indices = None
            n_val_labels = len(val_dataset)
        print(f"\nTrain dataset size: {n_train_labels} | Val dataset size: {n_val_labels}")

        trained_model, ckpt_path = load_trained_model(
            h_params, data_info, class_weights, last_ckpt=last_ckpt)
        print(f"Loaded model from: {ckpt_path}")

        print(f"\nExtract embeddings....\n")
    
        cache_extra = (str(fraction)
                       if data_info["dataset"] == "Immuno_Synapses" else "")
        feats_tr, labs_tr, _ = get_embeddings(
            extract_embeddings, trained_model, loaders["train"], device,
            ckpt_path=ckpt_path, split="train", extra=cache_extra,
            cache=cache, cache_dir=cache_dir)
        feats_eval, labs_eval, _ = get_embeddings(
            extract_embeddings, trained_model, loaders[eval_split], device,
            ckpt_path=ckpt_path, split=eval_split, extra=cache_extra,
            cache=cache, cache_dir=cache_dir)
        if train_indices is not None:
            feats_tr = feats_tr[train_indices]
            labs_tr = labs_tr[train_indices]

        # =================== Start Fraction Eval =======================

        n_steps = len(protocols)
        step = 0

        if "knn" in protocols:
            step += 1
            print(f"\nEval kNN.... {step}/{n_steps}")
            knn_metrics, knn_label_prob = evaluate_knn(
                feats_tr, labs_tr, feats_eval, labs_eval, n_classes,
                k=h_params.get("knn_k", 20))
            knn_auroc = compute_auroc(labs_eval, knn_label_prob, n_classes)
            record("knn", {**knn_metrics, **knn_auroc}, labs_eval,
                   knn_label_prob, benchm_folder, path_root)

        if "lin_probe" in protocols:
            step += 1
            print(f"\nEval lin probe.... {step}/{n_steps}")
            lp_metrics, lp_label_prob = evaluate_linear_classifier(
                feats_tr, labs_tr, feats_eval, labs_eval, n_classes)
            lp_auroc = compute_auroc(labs_eval, lp_label_prob, n_classes)
            record("lin_probe", {**lp_metrics, **lp_auroc}, labs_eval,
                   lp_label_prob, benchm_folder, path_root)

        if "xgboost" in protocols:
            step += 1
            print(f"\nEval xgboost.... {step}/{n_steps}")
            xgb_metrics, xgb_label_prob = evaluate_xgboost(
                feats_tr, labs_tr, feats_eval, labs_eval, n_classes, h_params["seed"])
            xgb_auroc = compute_auroc(labs_eval, xgb_label_prob, n_classes)
            record("xgboost", {**xgb_metrics, **xgb_auroc}, labs_eval,
                   xgb_label_prob, benchm_folder, path_root)

        if "finetune" in protocols:
            step += 1
            print(f"\nFine-tune - full.... {step}/{n_steps}\n")
            ft_metrics, ft_label_prob = run_finetune(
                trained_model.backbone, loaders, train_dataset, train_indices,
                data_info, h_params, logger, frozen=False,
                eval_split=eval_split)
            ft_auroc = compute_auroc(labs_eval, ft_label_prob, n_classes)
            record("finetune", {**ft_metrics, **ft_auroc}, labs_eval,
                   ft_label_prob, benchm_folder, path_root)

            # Extract embeddings with fine-tuned backbone & plot UMAP
            _, ft_class_weights = get_class_weights(loaders["train"].dataset, train_indices)
            ft_trained_model, ft_ckpt_path = load_trained_model(
                h_params, data_info, ft_class_weights, finetune=True)
            print(f"Loaded model from: {ft_ckpt_path}")

            if qualitative:
                ft_feats_eval, ft_labs_eval, ft_experiments = get_embeddings(
                    extract_embeddings, ft_trained_model, loaders[eval_split],
                    device, ckpt_path=ft_ckpt_path, split=eval_split,
                    extra=cache_extra, cache=cache, cache_dir=cache_dir)
                umap_path_ft = umap_visualization(
                    data_info, h_params, path_root, ft_feats_eval, ft_labs_eval,
                    ft_experiments, eval_type="ft_full")
                print(f"\nFT UMAP: {umap_path_ft}")

            try:
                ckpt_dir = get_checkpoint_dir(h_params, finetune=True, create=False)
                if "finetune" in ckpt_dir.parts and ckpt_dir.exists():
                    shutil.rmtree(ckpt_dir)
                    print(f"\n[CLEANUP] Removed finetune checkpoints at {ckpt_dir}")
                else:
                    print(f"\n[CLEANUP] Skipping deletion, unexpected path: {ckpt_dir}")
            except Exception as e:
                print(f"Couldn't delete finetune checkpoints: {e}")

    # ======================== STORING & CLEAN-UP ========================

    per_run_csv = os.path.join(
        run_folder, f"{run_root}-{h_params['model'].__name__}-metrics.csv")
    save_rows(rows, per_run_csv)
    print(f"\nSaved results to {per_run_csv}\n")

    if logger:
        logger.experiment.summary.update(scalar_summary(rows))

    return rows


# ===========================================================================
#  kNN neighbourhood-size ablation
# ===========================================================================

def knn_k_ablation(
        h_params: Dict[str, Any],
        data_info: Dict[str, Any],
        run_time: str,
        fractions=(0.1, 100),
        k_grid: Sequence[int] = (1, 2, 5, 10, 20, 50, 100, 200),
        eval_split: str = "val",
        weights: Sequence[str] = ("uniform",),
        cap_k: bool = False,
        last_ckpt: bool = False,
        cache: bool = True,
        cache_dir: str = None,
):
    """kNN macro-F1 as a function of k, at each fraction."""
    if eval_split not in ("val", "test"):
        raise ValueError(f"eval_split must be 'val' or 'test', got {eval_split!r}")
    if eval_split == "test":
        print("\n[WARNING] running the k ablation on the test split. Use "
              "eval_split='val' unless this is a final figure.\n")

    print(
        f"\n============== kNN k ABLATION ================= \n\n"
        f"Dataset:      {data_info['dataset']} \n"
        f"Model:        {h_params['model'].__name__} \n"
        f"Backbone:     {h_params['backbone'].__name__} \n"
        f"Init Type:    {h_params['init_type']} \n"
        f"Seed:         {h_params['seed']} \n"
        f"Fractions:    {list(fractions)} \n"
        f"k grid:       {list(k_grid)} \n"
        f"Eval split:   {eval_split} \n\n"
        f"===============================================\n"
    )

    run_folder, run_root = get_benchmark_dir(data_info, h_params, run_time)

    if data_info["dataset"] in ["RBC_Dataset", "Immuno_Synapses"]:
        data_path = data_info["data_dir"]
    else:
        data_path = None

    loaders, data_info = build_loaders(h_params, data_info, eval=True)

    class_names = data_info["classes"]
    n_classes = len(class_names)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if h_params["model"].__name__ == "Supervised":
        _, class_weights = get_class_weights(loaders["train"].dataset, subset_indices=None)
    else:
        class_weights = None

    rows = []
    for fraction in fractions:
        h_params.update({"fraction": fraction})

        print(f"\n\n ========================== {fraction}% "
              f"========================== \n\n")

        if data_info["dataset"] == "Immuno_Synapses":
            loaders, data_info = build_loaders(h_params, data_info, eval=True)

        if fraction < 100:
            train_dataset, train_indices = make_subset(
                loaders["train"].dataset, fraction, h_params["seed"])
            n_train_labels = log_subset(loaders["train"].dataset, train_indices,
                                        data_info, h_params, "train", class_names)
        else:
            train_dataset = loaders["train"].dataset
            train_indices = None
            n_train_labels = len(train_dataset)
        print(f"\nTrain dataset size: {n_train_labels}")

        trained_model, ckpt_path = load_trained_model(
            h_params, data_info, class_weights, last_ckpt=last_ckpt)
        print(f"Loaded model from: {ckpt_path}")

        print(f"\nExtract embeddings....\n")
        cache_extra = (str(fraction)
                       if data_info["dataset"] == "Immuno_Synapses" else "")
        feats_tr, labs_tr, _ = get_embeddings(
            extract_embeddings, trained_model, loaders["train"], device,
            ckpt_path=ckpt_path, split="train", extra=cache_extra,
            cache=cache, cache_dir=cache_dir)
        feats_eval, labs_eval, _ = get_embeddings(
            extract_embeddings, trained_model, loaders[eval_split], device,
            ckpt_path=ckpt_path, split=eval_split, extra=cache_extra,
            cache=cache, cache_dir=cache_dir)
        if train_indices is not None:
            feats_tr = feats_tr[train_indices]
            labs_tr = labs_tr[train_indices]

        rare = rare_class_count(labs_tr)
        print(f"Train features {feats_tr.shape} | {eval_split} features "
              f"{feats_eval.shape} | rarest class n={rare}"
              f"{' | rare-class cap ON' if cap_k else ''}\n")
        if rare <= 2:
            print(f"  NOTE: rarest class has {rare} training example(s). Every k\n"
                  f"  above that is a vote this class cannot win outright, and the\n"
                  f"  1-NN boundary for it is a single point -- so this fraction is\n"
                  f"  dominated by which cells the seed happened to draw. Read it\n"
                  f"  across seeds, not as one curve.\n")

        for scheme in weights:
            if len(weights) > 1:
                print(f"  ---- weighting: {scheme}")
            seen = set()

            for k in sorted(k_grid):
                k_eff = effective_k(k, labs_tr, cap_rare=cap_k)

                if k_eff in seen:
                    print(f"  k={k:<4} -> effective k={k_eff}, already run, "
                          f"skipping")
                    continue
                # Under any strictly monotone weighting, two neighbours of
                # different classes always resolve to the nearer one, so k=2
                # is 1-NN with a misleading label. Only "uniform" makes it a
                # real two-vote -- and there a 1-1 tie breaks toward the
                # lowest class index, which is arbitrary, so even k are
                # best avoided there too.
                if k_eff == 2 and scheme != "uniform":
                    print(f"  k={k:<4} -> effective k=2 is 1-NN under "
                          f"'{scheme}' weighting, skipping")
                    continue
                seen.add(k_eff)

                # No AUROC here, deliberately. kNN predict_proba has
                # resolution bounded by k -- at k=1 it is one-hot, so the ROC
                # curve has a single operating point. AUROC therefore rises
                # with k on probability granularity alone, and choosing k on
                # it would select the largest k in the grid for a reason that
                # has nothing to do with the embedding.
                knn_metrics, _ = evaluate_knn(
                    feats_tr, labs_tr, feats_eval, labs_eval, n_classes,
                    k=k, cap_rare=cap_k)

                metrics = {**knn_metrics, "knn_k_requested": k}
                rows.append(metric_row(run_time, h_params, data_info,
                                       "knn_sweep", metrics, class_names))
                flag = (" (above rare-class count)"
                        if metrics.get("knn_k_over_rare") else "")
                print(f"  k={k:<4} -> effective k={k_eff:<4} "
                      f"F1={metrics.get('f1_macro', float('nan')):.4f} "
                      f"acc={metrics.get('acc', float('nan')):.4f}{flag}")

    out_csv = os.path.join(
        run_folder, f"{run_root}-{h_params['model'].__name__}-knn-k-ablation.csv")
    save_rows(rows, out_csv)
    print(f"\nSaved {len(rows)} row(s) to {out_csv}\n")

    return rows


# ===========================================================================
#  kNN / linear probe against pretraining epoch 
# ===========================================================================

_EPOCH_PATTERNS = (
    re.compile(r"ep(?:och)?[=_-]?(\d+)", re.IGNORECASE),   # epoch=10, ep010
    re.compile(r"^(\d+)"),                                  # 199-0.09.ckpt
)


def _epoch_of(path: str) -> int:
    name = os.path.basename(path)
    for pattern in _EPOCH_PATTERNS:
        match = pattern.search(name)
        if match:
            return int(match.group(1))
    return -1


def _append_rows(new_rows, all_rows, out_csv: str) -> None:
    """Flush after every epoch so a killed job keeps what it finished."""
    if new_rows and isinstance(new_rows[0], dict):
        os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
        pd.DataFrame(new_rows).to_csv(
            out_csv, mode="a", header=not os.path.exists(out_csv), index=False)
    else:
        save_rows(all_rows, out_csv)


def _load_epoch_weights(model, ckpt_path: str):
    """Overwrite `model`'s weights from one checkpoint, in place."""
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = state.get("state_dict", state)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if len(missing) == len(list(model.state_dict())):
        raise KeyError(
            f"no weights in {os.path.basename(ckpt_path)} matched the model; "
            f"first checkpoint keys: {list(state)[:5]}")
    if missing or unexpected:
        print(f"    ({len(missing)} missing, {len(unexpected)} unexpected key(s))")
    return model


def benchmark_epochs(
        h_params: Dict[str, Any],
        data_info: Dict[str, Any],
        run_time: str,
        ckpt_dir: str = None,
        protocols: Sequence[str] = ("knn",),
        eval_split: str = "val",
        fraction=100,
        pattern: str = "*.ckpt",
        cache: bool = False,
        cache_dir: str = None,
        resume: bool = True,
):
    """Frozen-protocol score as a function of pretraining epoch."""
    protocols = tuple(protocols)
    frozen_only = set(ALL_PROTOCOLS) - {"finetune"}
    unknown = set(protocols) - frozen_only
    if unknown:
        raise ValueError(f"benchmark_epochs takes frozen protocols only "
                         f"({sorted(frozen_only)}); got {sorted(unknown)}")
    if eval_split not in ("val", "test"):
        raise ValueError(f"eval_split must be 'val' or 'test', got {eval_split!r}")
    if eval_split == "test":
        print("\n[WARNING] building the pretraining-budget curve on the test "
              "split. Use eval_split='val' -- this curve decides an epoch "
              "count, which is model selection.\n")

    h_params.update({"fraction": fraction})

    if ckpt_dir is None:
        ckpt_dir = str(get_checkpoint_dir(h_params, create=False))

    ckpts = sorted(glob.glob(os.path.join(ckpt_dir, pattern)), key=_epoch_of)
    ckpts = [c for c in ckpts if _epoch_of(c) >= 0]
    if not ckpts:
        raise FileNotFoundError(
            f"no checkpoints matching {pattern!r} with an epoch in the name "
            f"under {ckpt_dir}")

    print(
        f"\n============== EPOCH CURVE ================= \n\n"
        f"Dataset:      {data_info['dataset']} \n"
        f"Model:        {h_params['model'].__name__} \n"
        f"Backbone:     {h_params['backbone'].__name__} \n"
        f"Init Type:    {h_params['init_type']} \n"
        f"Seed:         {h_params['seed']} \n"
        f"Checkpoints:  {len(ckpts)}, epochs "
        f"{_epoch_of(ckpts[0])}-{_epoch_of(ckpts[-1])} \n"
        f"Protocols:    {', '.join(protocols)} \n"
        f"Fraction:     {fraction} \n"
        f"Eval split:   {eval_split} \n\n"
        f"============================================\n"
    )

    run_folder, run_root = get_benchmark_dir(data_info, h_params, run_time)
    out_csv = os.path.join(
        run_folder, f"{run_root}-{h_params['model'].__name__}-epoch-curve.csv")

    done = set()
    if resume and os.path.exists(out_csv):
        prior = pd.read_csv(out_csv)
        if {"epoch", "metric"} <= set(prior.columns):
            done = set(zip(prior["epoch"], prior["metric"]))
            print(f"Resuming: {len(done)} (epoch, protocol) pair(s) already present\n")

    if data_info["dataset"] in ["RBC_Dataset", "Immuno_Synapses"]:
        data_path = data_info["data_dir"]
    else:
        data_path = None
    loaders, data_info = build_loaders(h_params, data_info, eval=True)

    class_names = data_info["classes"]
    n_classes = len(class_names)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if h_params["model"].__name__ == "Supervised":
        _, class_weights = get_class_weights(loaders["train"].dataset, subset_indices=None)
    else:
        class_weights = None

    # One subset draw, reused for every epoch.
    if fraction < 100:
        train_dataset, train_indices = make_subset(
            loaders["train"].dataset, fraction, h_params["seed"])
        n_train_labels = log_subset(loaders["train"].dataset, train_indices,
                                    data_info, h_params, "train", class_names)
    else:
        train_dataset = loaders["train"].dataset
        train_indices = None
        n_train_labels = len(train_dataset)
    print(f"Train dataset size: {n_train_labels} | "
          f"{eval_split} size: {len(loaders[eval_split].dataset)}\n")

    # Built once; weights swapped per epoch below.
    trained_model, _ = load_trained_model(h_params, data_info, class_weights)

    rows = []
    for ckpt in ckpts:
        epoch = _epoch_of(ckpt)
        todo = [p for p in protocols if (epoch, p) not in done]
        if not todo:
            continue

        print(f"  epoch {epoch:>4}  ({os.path.basename(ckpt)})")
        _load_epoch_weights(trained_model, ckpt)

        feats_tr, labs_tr, _ = get_embeddings(
            extract_embeddings, trained_model, loaders["train"], device,
            ckpt_path=ckpt, split="train", cache=cache, cache_dir=cache_dir,
            verbose=False)
        feats_eval, labs_eval, _ = get_embeddings(
            extract_embeddings, trained_model, loaders[eval_split], device,
            ckpt_path=ckpt, split=eval_split, cache=cache, cache_dir=cache_dir,
            verbose=False)
        if train_indices is not None:
            feats_tr = feats_tr[train_indices]
            labs_tr = labs_tr[train_indices]

        epoch_rows = []
        for protocol in todo:
            if protocol == "knn":
                metrics, probs = evaluate_knn(
                    feats_tr, labs_tr, feats_eval, labs_eval, n_classes,
                    k=h_params.get("knn_k", 20))
            elif protocol == "lin_probe":
                metrics, probs = evaluate_linear_classifier(
                    feats_tr, labs_tr, feats_eval, labs_eval, n_classes)
            elif protocol == "xgboost":
                metrics, probs = evaluate_xgboost(
                    feats_tr, labs_tr, feats_eval, labs_eval, n_classes,
                    h_params["seed"])
            else:
                raise ValueError(protocol)

            metrics = {**metrics, **compute_auroc(labs_eval, probs, n_classes),
                       "epoch": epoch}
            epoch_rows.append(metric_row(run_time, h_params, data_info,
                                         protocol, metrics, class_names))
            print(f"    {protocol:<10} F1={metrics.get('f1_macro', float('nan')):.4f} "
                  f"acc={metrics.get('acc', float('nan')):.4f} "
                  f"AUROC={metrics.get('auroc', float('nan')):.4f}")

        rows += epoch_rows
        _append_rows(epoch_rows, rows, out_csv)

    print(f"\nSaved {len(rows)} row(s) to {out_csv}\n")
    return rows