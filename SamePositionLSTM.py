import argparse
import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)

def replace_function(source, name, replacement):
    tree = ast.parse(source)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    lines = source.splitlines(keepends=True)
    lines[node.lineno-1:node.end_lineno] = [replacement + "\n"]
    return "".join(lines)

VARIANT = """def build_variant(features, variant):
    source = build_model(features)
    layers = []
    for layer in source.layers:
        kind = layer.__class__.__name__
        if kind == 'LSTM':
            continue
        if kind == 'GRU':
            layers.append(tf.keras.layers.LSTM(16, return_sequences=True,
                activation='tanh', recurrent_activation='sigmoid'))
        else:
            layers.append(layer.__class__.from_config(layer.get_config()))
    result = tf.keras.Sequential(layers)
    result.build((None, features, 1))
    expected = {90: 17522, 34: 17074, 6: 16850}
    if features in expected:
        assert result.count_params() == expected[features]
    return result
"""

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--archive", type=Path, default=Path(__file__).resolve().parent/"evidence"/"source-split")
    parser.add_argument("--output-root", type=Path, default=Path.cwd())
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    project = args.project
    source = Path(__file__).resolve().parent
    archive = args.archive.resolve()
    required = [source/n for n in ("model.py","train-matched.py","collect-results.py","external-evaluation.py","prepare-data.py")]
    required += [archive/"source_split.npz", archive/"protocol.json",project/"train_test_network.csv",project/"RT_IOT2022"]
    required += [project/"prepared_corrected_grouped"/ds/name for ds in ("ton_iot","edge_iiot") for name in ("train.npz","validation.npz","test.npz","manifest.json")]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.check:
        import tensorflow as tf
        from importlib.util import spec_from_file_location, module_from_spec
        spec = spec_from_file_location("original_model",source/"model.py")
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        scope = {"tf":tf,"build_model":module.build_model}
        exec(VARIANT,scope)
        for width in (90,34,6):
            model = scope["build_variant"](width,"cnn_lstm")
            print("Input features",width,"parameters",model.count_params(),flush=True)
        print("Preflight passed. Training has not started.",flush=True)
        return
    output = args.resume.resolve() if args.resume else args.output_root.resolve()/("SamePositionResults_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    if args.resume:
        for ds in ("ton_iot", "edge_iiot"):
            for seed in (7, 42, 123, 2024):
                checkpoint = output/"primary"/(ds+"_cnn_lstm_seed"+str(seed))
                for name in ("metrics.json", "inference.h5", "predictions.csv", "history.csv"):
                    if not (checkpoint/name).is_file():
                        raise FileNotFoundError(checkpoint/name)
                metadata = json.loads((checkpoint/"metrics.json").read_text())
                assert metadata["parameters"] == {"ton_iot":17522,"edge_iiot":17074}[ds]
    output.mkdir(exist_ok=bool(args.resume))
    runtime = output/"code"
    runtime.mkdir(exist_ok=bool(args.resume))
    for name in ("model.py","collect-results.py","prepare-data.py"):
        shutil.copy2(source/name,runtime/name)
    collector_path = runtime/"collect-results.py"
    collector_path.write_text(collector_path.read_text(encoding="utf-8-sig").replace("cache.mkdir(parents=True,exist_ok=False)", "cache.mkdir(parents=True,exist_ok=True)"), encoding="utf-8")
    runner = replace_function((source/"train-matched.py").read_text(encoding="utf-8-sig"),"build_variant",VARIANT)
    runner = runner.replace("],verbose=1)", "],verbose=2)")
    for name in ("train-matched.py","train-original.py"):
        (runtime/name).write_text(runner,encoding="utf-8")
    external = (source/"external-evaluation.py").read_text(encoding="utf-8-sig")
    external = external.replace("RUNS = list(itertools.product(['cnn_gru', 'cnn_lstm', 'cnn'], [7, 42, 123, 2024]))","RUNS = list(itertools.product(['cnn_lstm'], [7, 42, 123, 2024]))")
    old = "train, val = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=31415).split(x, y, groups))"
    new = "with np.load(Path(__file__).resolve().parent / 'source_split.npz') as saved:\n        train, val = saved['train_rows'], saved['validation_rows']"
    assert old in external
    external = external.replace(old,new)
    external = external.replace("epochs=1 if a.smoke else 100,verbose=0","epochs=1 if a.smoke else 100,verbose=2")
    external = external.replace("a.output.mkdir(parents=True, exist_ok=False)", "a.output.mkdir(parents=True, exist_ok=True)")
    external = external.replace("        run.mkdir()", "        run.mkdir(exist_ok=True)")
    start = external.index("        history = net.fit(")
    end = external.index("        net.load_weights", start)
    training = external[start:end]
    replacement = "        history_file = run/'history.csv'\n        previous = pd.read_csv(history_file) if history_file.is_file() else None\n        complete = previous is not None and len(previous) > 0 and (len(previous) >= 100 or len(previous)-1-int(np.argmin(previous.val_loss.to_numpy())) >= 10)\n        if complete and weights_file.is_file():\n            from types import SimpleNamespace\n            history = SimpleNamespace(history={'val_loss': previous.val_loss.tolist()})\n            print('Reusing completed external training', variant, seed, flush=True)\n        else:\n            print('Starting external training', variant, seed, flush=True)\n" + "".join("    " + line for line in training.splitlines(keepends=True))
    external = external[:start] + replacement + external[end:]
    compile(external, "external-evaluation.py", "exec")
    shutil.copy2(archive/"source_split.npz", runtime/"source_split.npz")
    (runtime/"external-evaluation.py").write_text(external,encoding="utf-8")
    atomic_json(output/("resume-experiment.json" if args.resume else "experiment.json"),dict(model="same_position_lstm16",seeds=[7,42,123,2024],
        project=str(project),original_files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in required[:6]}))
    status = output/"status.json"
    log = output/"execution.log"
    def run(stage, command):
        atomic_json(status,dict(stage=stage,state="running",output=str(output)))
        print(stage,flush=True)
        with log.open("a",encoding="utf-8") as stream:
            stream.write("\n"+stage+"\n");stream.flush()
            process=subprocess.Popen([sys.executable,"-B","-u",*map(str,command)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace")
            for line in process.stdout:
                print(line,end="",flush=True)
                stream.write(line);stream.flush()
            code=process.wait()
        if code:
            atomic_json(status,dict(stage=stage,state="failed",exit_code=code,output=str(output)))
            raise RuntimeError("Stage failed: "+stage)
    print("Results:",output,flush=True)
    if not args.resume:
        run("Primary training: 8 runs",[runtime/"train-matched.py","--data-dir",project/"prepared_corrected_grouped","--output-dir",output/"primary","--variants","cnn_lstm","--seeds",7,42,123,2024,"--cpu"])
    else:
        print("Reusing all 8 completed primary runs; no primary retraining.", flush=True)
        if not (output/"primary"/"Research_Results.xlsx").is_file():
            run("Collecting completed primary results", [runtime/"collect-results.py", "--results-dir", output/"primary", "--data-dir", project/"prepared_corrected_grouped", "--output", output/"primary"/"Research_Results.xlsx"])
    profiling_rows = []
    import pandas as pd
    checkpoints = sorted(p for p in (output/"primary").glob("*_seed*") if p.is_dir() and (p/"metrics.json").is_file() and (p/"inference.h5").is_file())
    assert len(checkpoints) == 8, "Expected eight completed model directories"
    for repetition in (1, 2, 3):
        for checkpoint in checkpoints:
            result_file = checkpoint / f"repeated-profile-{repetition}.json"
            if not result_file.is_file():
                run(f"CPU profiling {checkpoint.name}, repeat {repetition}",
                [runtime/"collect-results.py", "--worker", checkpoint,
                 "--worker-output", result_file, "--data-dir", project/"prepared_corrected_grouped",
                 "--threads", 1, "--samples", 100, "--batch-size", 32])
            result = json.loads(result_file.read_text())
            profiling_rows.append(dict(repetition=repetition, **result))
            pd.DataFrame(profiling_rows).to_csv(output/"cpu-repeated-processes.csv", index=False)
    run("External training and evaluation: 4 runs",[runtime/"external-evaluation.py",project,output/"external"])
    import pandas as pd
    from sklearn.metrics import accuracy_score, f1_score
    external_file=output/"external"/"external-results.csv"
    frame=pd.read_csv(external_file)
    for column in ("TP", "TN", "FP", "FN"):
        frame[column] = frame[column].astype(float)
    frame["accuracy"]=(frame.TN+frame.TP)/(frame.TN+frame.TP+frame.FP+frame.FN)
    frame["macro_f1"]=(frame.TP/(2*frame.TP+frame.FP+frame.FN)+frame.TN/(2*frame.TN+frame.FP+frame.FN))
    frame["mcc"]=(frame.TP*frame.TN-frame.FP*frame.FN)/(((frame.TP+frame.FP)*(frame.TP+frame.FN)*(frame.TN+frame.FP)*(frame.TN+frame.FN))**0.5)
    frame["precision"]=frame.TP/(frame.TP+frame.FP)
    frame.to_csv(external_file,index=False)
    frame.groupby(["model","cohort","operating_point"])[["accuracy","macro_f1","mcc","precision","recall","FPR","roc_auc"]].agg(["mean","std"]).to_csv(output/"external"/"external-summary.csv")
    atomic_json(status,dict(stage="completed",state="completed",output=str(output)))
    print("Completed. Results:",output,flush=True)

if __name__ == "__main__":
    main()

