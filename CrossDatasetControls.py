import argparse
import csv
import hashlib
import json
import os
import time
from datetime import datetime
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_class_weight

SEEDS = (7, 42, 123, 2024)
BUDGETS = (0.001, 0.01, 0.05)
FEATURES = ("duration", "forward_packets", "backward_packets", "protocol_tcp", "protocol_udp", "protocol_icmp")
BENIGN = {"MQTT_Publish", "Thing_Speak", "Wipro_bulb"}
ATTACK = {"ARP_poisioning", "DDOS_Slowloris", "DOS_SYN_Hping", "Metasploit_Brute_Force_SSH", "NMAP_FIN_SCAN", "NMAP_OS_DETECTION", "NMAP_TCP_scan", "NMAP_UDP_SCAN", "NMAP_XMAS_TREE_SCAN"}

def read_inputs(data, fields):
    values = data[list(fields)].to_numpy(dtype=np.float64)
    protocol = data["proto"].str.strip().str.lower().to_numpy()
    assert np.isfinite(values).all() and (values >= 0).all()
    assert set(protocol) <= {"tcp", "udp", "icmp"}
    matrix = np.column_stack([values, *(protocol == p for p in ("tcp", "udp", "icmp"))])
    matrix[matrix == 0] = 0
    return matrix

def transform(raw, scaler):
    return np.column_stack([scaler.transform(raw[:, :3]), raw[:, 3:]]).astype(np.float32)

def width_matched_cnn():
    layers = tf.keras.layers
    model = tf.keras.Sequential([
        layers.Input(shape=(6, 1)),
        layers.Conv1D(8, 3, strides=1, padding="same"),
        layers.LeakyReLU(alpha=0.3),
        layers.MaxPooling1D(2, strides=2, padding="same"),
        layers.LeakyReLU(alpha=0.3),
        layers.Conv1D(16, 3, strides=1, padding="same"),
        layers.MaxPooling1D(2, strides=1, padding="same"),
        layers.Conv1D(16, 3, strides=1, padding="same"),
        layers.LeakyReLU(alpha=0.3),
        layers.MaxPooling1D(2, strides=1, padding="same"),
        layers.Conv1D(32, 3, strides=1, padding="same"),
        layers.LeakyReLU(alpha=0.3),
        layers.MaxPooling1D(2, strides=1, padding="same"),
        layers.Conv1D(16, 1, padding="same", activation="tanh", name="pointwise_control"),
        layers.LeakyReLU(alpha=0.3),
        layers.MaxPooling1D(2, strides=1, padding="same"),
        layers.Conv1D(64, 3, strides=1, padding="same"),
        layers.LeakyReLU(alpha=0.3),
        layers.MaxPooling1D(2, strides=2, padding="same"),
        layers.Conv1D(32, 3, strides=1, padding="same"),
        layers.LeakyReLU(alpha=0.3),
        layers.Conv1D(16, 3, strides=1, padding="same", activation="linear"),
        layers.Flatten(),
        layers.Dense(2, activation="softmax")
    ])
    return model

def thresholds(scores, labels):
    negative = np.sort(scores[labels == 0])[::-1]
    points = {"fixed_0.5": 0.5}
    for ceiling in BUDGETS:
        allowed = int(np.floor(ceiling * len(negative)))
        points[f"validation_fpr_{ceiling:g}"] = float(np.nextafter(negative[allowed], np.inf))
        assert np.sum(negative >= points[f"validation_fpr_{ceiling:g}"]) <= allowed
    return points

def rows_for_scores(model, seed, cohort, labels, scores, points):
    assert set(labels) == {0, 1}
    auc = roc_auc_score(labels, scores)
    ap = average_precision_score(labels, scores)
    rows = []
    for name, cutoff in points.items():
        predictions = scores >= cutoff
        tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
        rows.append(dict(model=model, seed=seed, cohort=cohort, operating_point=name, threshold=cutoff,
                         TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp), FPR=fp/(fp+tn), recall=tp/(tp+fn),
                         roc_auc=auc, average_precision=ap, accuracy=accuracy_score(labels,predictions),
                         macro_f1=f1_score(labels,predictions,average="macro")))
    return rows

def write_csv(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path.cwd())
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()

    source_path = args.project / "train_test_network.csv"
    external_path = args.project / "RT_IOT2022"
    protocol = json.loads((args.archive / "protocol.json").read_text())
    assert tuple(protocol["features"]) == FEATURES
    assert hashlib.sha256(source_path.read_bytes()).hexdigest() == protocol["source_sha256"]
    data = pd.read_csv(source_path, usecols=["duration", "src_pkts", "dst_pkts", "proto", "label"])
    raw = read_inputs(data, ("duration", "src_pkts", "dst_pkts"))
    labels = data["label"].to_numpy(dtype=np.int64)
    with np.load(args.archive / "source_split.npz") as split:
        train = split["train_rows"]
        validation = split["validation_rows"]
    assert len(train) == protocol["train_size"] == 202631
    assert len(validation) == protocol["validation_size"] == 8408
    assert len(np.intersect1d(train, validation)) == 0
    assert np.bincount(labels[train]).tolist() == protocol["train_class_counts"]
    assert np.bincount(labels[validation]).tolist() == protocol["validation_class_counts"]
    scaler = StandardScaler().fit(raw[train, :3])
    np.testing.assert_allclose(scaler.mean_, protocol["scaler_mean"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(scaler.scale_, protocol["scaler_scale"], rtol=1e-12, atol=1e-12)

    xt, xv = transform(raw[train], scaler), transform(raw[validation], scaler)
    train_vectors = {row.tobytes() for row in xt}
    assert all(row.tobytes() not in train_vectors for row in xv)
    yt, yv = labels[train], labels[validation]
    weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=yt)
    np.testing.assert_allclose(weights, protocol["class_weights"], rtol=1e-12)

    print("Verified archived source split: 202631 training / 8408 validation", flush=True)
    print("Width-matched CNN parameters:", width_matched_cnn().count_params(), flush=True)
    if args.check:
        assert external_path.is_file()
        print("Preflight check passed. No training was performed.", flush=True)
        return

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = args.output_root / ("CrossDatasetControls_" + stamp)
    output.mkdir(parents=True, exist_ok=False)
    joblib.dump(scaler, output / "source-scaler.joblib")
    np.savez_compressed(output / "source_split.npz", train_rows=train, validation_rows=validation)
    (output / "protocol.json").write_text(json.dumps(dict(protocol, additional_models=["tree_depth10", "cnn_width_matched"],
        external_sha256=hashlib.sha256(external_path.read_bytes()).hexdigest()), indent=2))

    fitted = []
    for model_name in ("tree_depth10", "cnn_width_matched"):
        for seed in SEEDS:
            number = len(fitted) + 1
            run = output / f"{model_name}_seed{seed}"
            run.mkdir()
            print(f"[{number}/8] Training {model_name}, seed {seed}", flush=True)
            start = time.perf_counter()
            if model_name == "tree_depth10":
                model = DecisionTreeClassifier(max_depth=10, random_state=seed)
                model.fit(xt, yt, sample_weight=weights[yt])
                val_scores = model.predict_proba(xv)[:, 1].astype(np.float64)
                joblib.dump(model, run / "model.joblib")
                stats = dict(tree_nodes=model.tree_.node_count, tree_depth=model.get_depth(), parameters=None, best_epoch=None)
            else:
                tf.keras.backend.clear_session()
                tf.keras.utils.set_random_seed(seed)
                model = width_matched_cnn()
                model.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="sparse_categorical_crossentropy")
                checkpoint = run / "best.weights.h5"
                history = model.fit(xt[..., None], yt, sample_weight=weights[yt],
                    validation_data=(xv[..., None], yv), batch_size=1024, epochs=100, verbose=2,
                    callbacks=[tf.keras.callbacks.ModelCheckpoint(str(checkpoint), monitor="val_loss", save_best_only=True, save_weights_only=True),
                               tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10),
                               tf.keras.callbacks.CSVLogger(str(run / "history.csv"))])
                model.load_weights(str(checkpoint))
                val_scores = model.predict(xv[..., None], batch_size=1024, verbose=0)[:, 1].astype(np.float64)
                stats = dict(tree_nodes=None, tree_depth=None, parameters=model.count_params(), best_epoch=int(np.argmin(history.history["val_loss"])) + 1)
            points = thresholds(val_scores, yv)
            elapsed = time.perf_counter() - start
            fitted.append(dict(model=model_name, seed=seed, thresholds=points, fitting_seconds=elapsed, **stats))
            (output / "frozen-thresholds.json").write_text(json.dumps(fitted, indent=2))
            print(f"Completed {model_name} seed {seed}; thresholds frozen", flush=True)

    data = pd.read_csv(external_path, usecols=["flow_duration", "fwd_pkts_tot", "bwd_pkts_tot", "proto", "Attack_type"])
    assert set(data.Attack_type) == BENIGN | ATTACK
    external_raw = read_inputs(data, ("flow_duration", "fwd_pkts_tot", "bwd_pkts_tot"))
    external_labels = (~data.Attack_type.isin(BENIGN)).to_numpy(dtype=int)
    assert len(external_labels) == 123117 and np.bincount(external_labels).tolist() == [12507, 110610]
    external = transform(external_raw, scaler)
    source_values = {row.tobytes() for row in raw[train]}
    matched = np.array([row.tobytes() in source_values for row in external_raw])
    cohorts = (("all", np.ones(len(external), dtype=bool)), ("matched_input", matched), ("unseen_input", ~matched))
    results = []
    for index, spec in enumerate(fitted, 1):
        name, seed = spec["model"], spec["seed"]
        run = output / f"{name}_seed{seed}"
        print(f"[{index}/8] Evaluating {name}, seed {seed} on RT-IoT2022", flush=True)
        if name == "tree_depth10":
            model = joblib.load(run / "model.joblib")
            scores = model.predict_proba(external)[:, 1].astype(np.float64)
        else:
            tf.keras.backend.clear_session()
            model = width_matched_cnn()
            model.load_weights(str(run / "best.weights.h5"))
            scores = model.predict(external[..., None], batch_size=1024, verbose=0)[:, 1].astype(np.float64)
        for cohort, mask in cohorts:
            results.extend(rows_for_scores(name, seed, cohort, external_labels[mask], scores[mask], spec["thresholds"]))
        write_csv(output / "external-results.csv", results)

    assert len(results) == 96
    frame = pd.DataFrame(results)
    metrics = ["FP", "FN", "FPR", "recall", "roc_auc", "average_precision", "accuracy", "macro_f1"]
    frame.groupby(["model", "cohort", "operating_point"])[metrics].agg(["mean", "std"]).to_csv(output / "external-summary.csv")
    existing = Path(__file__).resolve().parent / "evidence" / "external" / "external-results.csv"
    if existing.is_file():
        prior = pd.read_csv(existing)
        assert {"cnn_gru", "cnn_lstm", "cnn"} <= set(prior["model"])
        combined = pd.concat([prior, frame], ignore_index=True)
        common = ["FP", "FN", "FPR", "recall", "roc_auc", "average_precision"]
        combined.groupby(["model", "cohort", "operating_point"])[common].agg(["mean", "std"]).to_csv(output / "comparison-summary.csv")
    print("Completed. Results:", output, flush=True)

if __name__ == "__main__":
    main()

