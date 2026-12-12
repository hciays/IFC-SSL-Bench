import lightning as L
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import umap
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import label_binarize, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from torch import cat, softmax
import xgboost as xgb

from data_processing.data_loader import make_weighted_loader
from models.finetune_model import FinetuneModel
from utils.utils import get_params_text, get_checkpoint_dir, get_class_weights


def l2_normalize_np(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + eps)


def _discrete_cmap(name: str, n: int):
    """Discrete colormap with n entries."""
    try:
        from matplotlib import colormaps
        return colormaps[name].resampled(n)
    except (ImportError, AttributeError, KeyError):
        return plt.cm.get_cmap(name, n)


def _scores(y_true, y_pred, n_classes):
    """Accuracy, macro F1 and per-class F1, with the label set pinned."""
    labels = list(range(n_classes))
    return {
        "acc": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro",
                             labels=labels, zero_division=0),
        "f1_class": f1_score(y_true, y_pred, average=None,
                             labels=labels, zero_division=0),
    }


def compute_auroc(labels_test, probs, n_classes):
    """Macro one-vs-rest AUROC. Returns the number, draws nothing."""
    try:
        y_bin = label_binarize(labels_test, classes=list(range(n_classes)))
        return {"auroc": roc_auc_score(y_bin, probs, average="macro",
                                       multi_class="ovr")}
    except ValueError:
        return {"auroc": float("nan")}


def rare_class_count(labels_train) -> int:
    """Training examples in the rarest present class."""
    counts = np.bincount(np.asarray(labels_train).reshape(-1))
    counts = counts[counts > 0]
    return int(counts.min()) if counts.size else 0


def effective_k(k: int, labels_train, cap_rare: bool = True) -> int:
    """k reduced to what the training set can actually support.

    Two separate bounds:

    * k <= n_train is a hard sklearn requirement, always applied.
    * k <= (rarest class count) is a modelling choice, applied when
      `cap_rare`. The reasoning: if class c has m training examples and
      k > 2m, c's m votes can be outnumbered by a single other class, so a
      query from c can lose however good the embedding is. Capping at m
      keeps every class winnable. Distance weighting softens this -- one
      very close neighbour can outweigh several distant ones -- so it is a
      guard rather than a theorem.
    """
    n_train = len(np.asarray(labels_train).reshape(-1))
    k_eff = min(k, n_train)
    if cap_rare:
        rare = rare_class_count(labels_train)
        if rare:
            k_eff = min(k_eff, rare)
    return int(max(1, k_eff))


def evaluate_knn(embs_train, labels_train, embs_test, labels_test,
                 n_classes, k: int = 20, cap_rare: bool = True):
    """Cosine kNN on L2-normalised features. """
    embs_train = l2_normalize_np(np.asarray(embs_train))
    embs_test = l2_normalize_np(np.asarray(embs_test))

    k_eff = effective_k(k, labels_train, cap_rare=cap_rare)
    rare = rare_class_count(labels_train)
    knn = KNeighborsClassifier(n_neighbors=k_eff, metric="cosine",
                               weights="uniform")
    knn.fit(embs_train, labels_train)

    predictions = knn.predict(embs_test)
    label_proba = knn.predict_proba(embs_test)

    return {**_scores(labels_test, predictions, n_classes),
            "knn_k": k_eff,
            "knn_k_requested": k,
            "knn_k_capped": k_eff < k,
            "knn_k_over_rare": k_eff > rare,
            "n_rare_class": rare}, label_proba


def evaluate_linear_classifier(embs_train, labels_train, embs_test, labels_test,
                               n_classes, c_grid=(0.01, 0.1, 1.0, 10.0, 100.0)):
    """Linear probe with the regularisation strength selected on train.

    A fixed C=1.0 can leave the probe differently regularised for each
    representation, which confounds a comparison whose subject IS the
    representation. The sweep is cross-validated on the training features
    only -- the evaluation split is never touched.
    """
    scaler = StandardScaler().fit(embs_train)
    embs_train = scaler.transform(embs_train)
    embs_test = scaler.transform(embs_test)

    labels_train = np.asarray(labels_train).reshape(-1)
    best_c, best_score = 1.0, -1.0

    # Needs at least 2 examples of the rarest class to split at all.
    counts = np.bincount(labels_train)
    n_splits = int(min(3, counts[counts > 0].min()))

    if len(c_grid) > 1 and n_splits >= 2:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
        for c in c_grid:
            fold_scores = []
            for tr, va in cv.split(embs_train, labels_train):
                clf = LogisticRegression(C=c, max_iter=2000,
                                         class_weight="balanced")
                clf.fit(embs_train[tr], labels_train[tr])
                fold_scores.append(f1_score(
                    labels_train[va], clf.predict(embs_train[va]),
                    average="macro", labels=list(range(n_classes)),
                    zero_division=0))
            mean_score = float(np.mean(fold_scores))
            if mean_score > best_score:
                best_c, best_score = c, mean_score

    clf = LogisticRegression(C=best_c, max_iter=2000, class_weight="balanced")
    clf.fit(embs_train, labels_train)

    predictions = clf.predict(embs_test)
    label_proba = clf.predict_proba(embs_test)

    return {**_scores(labels_test, predictions, n_classes),
            "lp_C": best_c}, label_proba


def evaluate_xgboost(embs_train, labels_train, embs_test, labels_test, n_classes, seed):
    """Gradient-boosted trees on frozen features."""
    scaler = StandardScaler().fit(embs_train)
    embs_train = scaler.transform(embs_train)
    embs_test = scaler.transform(embs_test)

    params = {
        "objective": "multi:softprob",
        "num_class": n_classes,
        "eval_metric": "mlogloss",
        "seed": seed,
        "n_jobs": -1,
        "tree_method": "hist",
    }

    weights = compute_sample_weight("balanced", np.asarray(labels_train).reshape(-1))
    dtrain = xgb.DMatrix(embs_train, label=labels_train, weight=weights)
    dtest = xgb.DMatrix(embs_test, label=labels_test)

    model = xgb.train(
        params,
        dtrain,
        num_boost_round=500,
        verbose_eval=False
    )

    # predict returns the probability matrix for multi:softprob
    label_proba = model.predict(dtest)
    predictions = np.argmax(label_proba, axis=1)

    return _scores(labels_test, predictions, n_classes), label_proba


def roc_auc_visualization(model, data_info, h_params, path_root, labels_test, probs, metric):
    """ROC curves plus macro AUROC."""
    n_classes = len(data_info["classes"])
    test_labels_bin = label_binarize(labels_test, classes=range(n_classes))
    metrics = compute_auroc(labels_test, probs, n_classes)
    roc_auc = metrics["auroc"]

    fig, ax = plt.subplots(dpi=350)
    for i in range(probs.shape[1]):
        fpr, tpr, _ = roc_curve(test_labels_bin[:, i], probs[:, i])
        ax.plot(fpr, tpr, label=data_info['classes'][i][:20])

    ax.plot([0, 1], [0, 1], 'k--')
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{data_info['dataset']}, {model.__class__.__name__}, {h_params['backbone'].__name__}: "
                 f"ROC (AUC: {roc_auc:.3f}, {metric})")

    ax.legend(loc='lower right')

    params_txt = get_params_text(h_params, data_info)
    fig.text(0.05, -0.035, params_txt, ha='left', va='bottom', fontsize=8, family='monospace')
    fig.subplots_adjust(bottom=0.15)  # make space at bottom

    file_name = f"{path_root}-{model.__class__.__name__}-rocauc-{metric}.png"
    fig.savefig(file_name, bbox_inches='tight', dpi=350)
    plt.close(fig)

    return metrics


def umap_visualization(
        data_info, h_params, path_root, embeddings, labels, experiments, eval_type="", n_neighbors=15, min_dist=0.4,
):
    # Preprocess
    embs = l2_normalize_np(np.asarray(embeddings))
    labs = np.asarray(labels).reshape(-1)  # ensure shape (N,)
    if experiments is not None:
        experiments = np.asarray(experiments)

    # Fit UMAP once with 3 components
    reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, n_components=2, random_state=h_params["seed"],)
    U = reducer.fit_transform(embs)  # (N, 3)

    # Colormap (tab10 up to 10 classes, else tab20)
    n_classes = len(data_info["classes"])
    cmap = _discrete_cmap("tab10", n_classes)

    # Figure
    fig, ax = plt.subplots(figsize=(6, 5), dpi=350)

    title = (f"{data_info['dataset']}, {h_params['model'].__name__}, {h_params['backbone'].__name__}, {eval_type} - UMAP")
    ax.set_title(title)

    # 2D scatter: UMAP1 vs UMAP2
    if experiments is not None:
        exp_markers = {"Experiment_1": "o", "Experiment_2": "x", "Experiment_3": "*", "Experiment_4": "P"}
        for exp, marker in exp_markers.items():
            mask = experiments == exp
            ax.scatter(U[mask, 0], U[mask, 1], c=labs[mask], cmap=cmap, s=10, marker=marker,)
    else:
        ax.scatter(U[:, 0], U[:, 1], c=labs, cmap=cmap, s=10)

    # Legends
    handles_cls = [
        mpatches.Patch(color=cmap(i), label=str(data_info["classes"][i])[:20])
        for i in range(n_classes)
    ]
    fig.legend(handles=handles_cls, loc="lower center", ncol=min(n_classes, 3), bbox_to_anchor=(0.5, -0.02))
    if experiments is not None:
        handles_exp = [
            Line2D(
                [0], [0],
                marker=marker, linestyle="None", markersize=7, markerfacecolor="black",
                markeredgecolor="gray", label=exp,
            ) for exp, marker in exp_markers.items()
        ]
        fig.legend(handles=handles_exp, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.08))
    fig.subplots_adjust(bottom=0.2, wspace=0.0)

    # Save
    file_name = f"{path_root}-{h_params['model'].__name__}-umap.png"
    if eval_type:
        file_name = f"{path_root}-{h_params['model'].__name__}-{eval_type}-umap.png"
    fig.savefig(file_name, bbox_inches="tight", dpi=350)
    plt.close(fig)
    return file_name


def pca_visualization(data_info, h_params, path_root, embeddings, labels, experiments):
    embs = np.asarray(embeddings)
    labs = np.asarray(labels)
    if experiments is not None:
        experiments = np.asarray(experiments)

    # Standardize features before PCA
    embs = StandardScaler().fit_transform(embs)

    # Fit PCA once with 3 components; use first 2 for 2D plot
    pca = PCA(n_components=2, random_state=h_params["seed"])
    Z = pca.fit_transform(embs)  # shape (N, 3)
    var_ratio = pca.explained_variance_ratio_
    var2 = var_ratio[:2].sum() * 100.0

    # Choose a qualitative colormap that covers your class count
    n_classes = len(data_info["classes"])
    cmap = _discrete_cmap("tab10", n_classes)

    # Build the figure with 2D and 3D subplots
    fig, ax = plt.subplots(figsize=(6, 5), dpi=350)

    title = (f"{data_info['dataset']}, {h_params['model'].__name__}, "
             f"{h_params['backbone'].__name__} - PCA (total: {var2:.1f}%)")
    ax.set_title(title)

    # 2D scatter: PC1 vs PC2
    if experiments is not None:
        exp_markers = {"Experiment_1": "o", "Experiment_2": "x", "Experiment_3": "*", "Experiment_4": "P"}
        for exp, marker in exp_markers.items():
            mask = experiments == exp
            ax.scatter(Z[mask, 0], Z[mask, 1], c=labs[mask], cmap=cmap, s=10, marker=marker,)
    else:
        ax.scatter(Z[:, 0], Z[:, 1], c=labs, cmap=cmap, s=10)

    # Legend with class names
    handles = [
        mpatches.Patch(color=cmap(i), label=data_info["classes"][i][:20])
        for i in range(n_classes)
    ]
    fig.legend(handles=handles, loc="lower center", ncol=min(n_classes, 3), bbox_to_anchor=(0.5, -0.02))
    if experiments is not None:
        handles_exp = [
            Line2D(
                [0], [0],
                marker=marker, linestyle="None", markersize=7, markerfacecolor="black",
                markeredgecolor="gray", label=exp,
            ) for exp, marker in exp_markers.items()
        ]
        fig.legend(handles=handles_exp, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.08))
    fig.subplots_adjust(bottom=0.2, wspace=0.0)

    file_name = f"{path_root}-{h_params['model'].__name__}-pca.png"
    fig.savefig(file_name, bbox_inches="tight", dpi=350)
    plt.close(fig)

    return file_name


def run_finetune(
        backbone, loaders, train_dataset, subset_indices, data_info, h_params,
        logger, frozen, eval_split: str = "test"
):
    """Fine-tune the backbone and score it on `eval_split`."""
    checkpt_dir = get_checkpoint_dir(h_params, finetune=True, create=True)
    n_classes = len(data_info["classes"])

    # build weighted dataloader for training set
    labels, class_weights = get_class_weights(loaders["train"].dataset, subset_indices)
    print(f"New training dataset length: {len(train_dataset)}")
    loader_train = make_weighted_loader(h_params, train_dataset, class_weights, labels)

    lr = h_params["lr_finetune"]
    ft_model = FinetuneModel(backbone, n_classes, class_weights, freeze=frozen,
                             lr_backbone=lr, lr_head=lr)
    checkpoint = ModelCheckpoint(
        dirpath=checkpt_dir,
        monitor="ft_val_f1m",
        mode="max",
        save_top_k=1,
        save_last=True,
        filename="{epoch:02d}-{ft_val_loss:.2f}-{ft_val_f1m:.3f}"
    )
    patience = 3 if len(loaders["val"].dataset) < 10000 else 5
    early_stopping = EarlyStopping(
        monitor="ft_val_f1m",
        mode="max",
        patience=patience,
        min_delta=0.0,
        verbose=True,
    )

    trainer = L.Trainer(
        max_epochs=h_params["max_epochs"],
        accelerator="auto",
        devices=1,
        logger=logger,
        callbacks=[checkpoint, early_stopping],
        enable_progress_bar=False,
    )

    # run fine-tuning
    trainer.fit(ft_model, loader_train, loaders["val"])

    # get predictions
    pred_batches = trainer.predict(ft_model, loaders[eval_split], ckpt_path="best")
    logits = cat([b["logits"] for b in pred_batches], dim=0)
    labels = cat([b["labels"] for b in pred_batches], dim=0).cpu().numpy()

    label_proba = softmax(logits, dim=1).cpu().numpy()
    predictions = label_proba.argmax(axis=1)

    return {**_scores(labels, predictions, n_classes),
            "ft_lr": lr,
            "ft_epochs_run": trainer.current_epoch}, label_proba


def plot_confusion_matrix(labels, predictions, class_names, out_path,
                          normalize="true", title=None):
    """Row-normalised confusion matrix (each row = per-class recall).

    Args:
        labels:      1-D array of integer ground-truth labels.
        predictions: 1-D array of integer predictions.
        class_names: list of class names, index i = integer label i.
        out_path:    path WITHOUT extension; .csv/.pdf/.png are appended.
        normalize:   "true" (row), "pred" (column), "all", or None.
        title:       optional figure title.

    Returns:
        Path to the written .png.
    """
    n = len(class_names)
    lbl = list(range(n))

    counts = confusion_matrix(labels, predictions, labels=lbl)
    np.savetxt(out_path + ".csv", counts, delimiter=",", fmt="%d",
               header=",".join(class_names), comments="")

    cm = np.nan_to_num(
        confusion_matrix(labels, predictions, labels=lbl, normalize=normalize))

    fig, ax = plt.subplots(figsize=(0.55 * n + 2.2, 0.55 * n + 1.9), dpi=300)
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)

    for i in range(n):
        for j in range(n):
            if counts[i, j] == 0 and i != j:
                continue                       # leave true zeros blank
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                    fontsize=12, color="white" if cm[i, j] > 0.55 else "0.15")

    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=12)
    ax.set_yticklabels(class_names, fontsize=12)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    if title:
        ax.set_title(title, fontsize=8, pad=8)

    for i, s in enumerate(counts.sum(axis=1)):   # support per true class
        ax.text(n - 0.35, i, f"n={s}", fontsize=5, color="0.45", va="center")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.08).ax.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(out_path + ".pdf", bbox_inches="tight")
    fig.savefig(out_path + ".png", bbox_inches="tight")
    plt.close(fig)
    return out_path + ".png"


def pool_confusion_csvs(csv_paths, class_names, out_path, **kwargs):
    """Sum per-seed count matrices, then plot the pooled result.

    Correct way to aggregate seeds: sum counts first, normalise once.
    Averaging already-normalised matrices weights seeds unequally.
    """
    total = None
    for p in csv_paths:
        c = np.loadtxt(p, delimiter=",", skiprows=1, dtype=int)
        total = c if total is None else total + c

    n = len(class_names)
    np.savetxt(out_path + ".csv", total, delimiter=",", fmt="%d",
               header=",".join(class_names), comments="")
    y_true = np.repeat(np.arange(n), total.sum(axis=1))
    y_pred = np.concatenate([np.repeat(np.arange(n), row) for row in total])
    return plot_confusion_matrix(y_true, y_pred, class_names, out_path, **kwargs)