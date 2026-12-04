"""First-semester outcome classification and portable inference weights."""
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
DIGEST = "3afcbff1f087790ae1e2161d9a25ce8264aa8f7e329e6c02ad4031e93f0f22df"
SEED = 42
LABELS = ["Dropout", "Enrolled", "Graduate"]
COURSES = {
    33: "Biofuel Production Technologies", 171: "Animation and Multimedia Design",
    8014: "Social Service · evening", 9003: "Agronomy", 9070: "Communication Design",
    9085: "Veterinary Nursing", 9119: "Informatics Engineering",
    9130: "Equine Studies", 9147: "Management · daytime",
    9238: "Social Service · daytime", 9254: "Tourism", 9500: "Nursing",
    9556: "Oral Hygiene", 9670: "Advertising and Marketing Management",
    9773: "Journalism and Communication", 9853: "Basic Education",
    9991: "Management · evening",
}
INPUTS = ["course", "enrolled", "passed", "evaluations", "grade"]
NUMERIC = INPUTS[1:] + ["passRate"]
NAMES = {"logistic": "Logistic regression", "boosting": "Histogram gradient boosting"}

def load_data(path=ROOT / "data/semester.csv"):
    path = Path(path)
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("The dataset differs from the pinned UCI subset.")
    table = pd.read_csv(path)
    assert set(table.outcome) == set(LABELS) and set(table.course) == set(COURSES)
    assert not table.isna().any().any()
    assert table.groupby("course").daytime.nunique().max() == 1
    return table

def design(table):
    x = table[INPUTS].copy()
    x["passRate"] = x.passed.div(x.enrolled.where(x.enrolled > 0)).fillna(0)
    return x

def partition(table):
    # Group identical observed inputs. Distinct students can share a profile and differ in outcome.
    groups = table.groupby(INPUTS, sort=True).ngroup()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train, test = next(splitter.split(table, table.outcome, groups))
    assert not set(groups.iloc[train]) & set(groups.iloc[test])
    return train, test, groups

def score(actual, predicted):
    report = classification_report(actual, predicted, labels=LABELS, output_dict=True, zero_division=0)
    return {
        "accuracy": accuracy_score(actual, predicted),
        "macroF1": f1_score(actual, predicted, labels=LABELS, average="macro"),
        "classes": {k: report[k] for k in LABELS},
        "matrix": confusion_matrix(actual, predicted, labels=LABELS).tolist(),
    }

def fit_experiment(table):
    train, test, groups = partition(table)
    x, y = design(table), table.outcome
    train_x, train_y = x.iloc[train], y.iloc[train]
    folds = list(StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED).split(
        train_x, train_y, groups.iloc[train]))
    for a, b in folds:
        assert not set(groups.iloc[train].iloc[a]) & set(groups.iloc[train].iloc[b])
    specs = {
        "logistic": (LogisticRegression(max_iter=2500, random_state=SEED),
                     {"C": [0.1, 1, 10], "class_weight": [None, "balanced"]}),
        "boosting": (HistGradientBoostingClassifier(learning_rate=.07, min_samples_leaf=25,
                     early_stopping=False, random_state=SEED),
                     {"max_iter": [60, 120], "max_leaf_nodes": [3, 7, 15],
                      "class_weight": [None, "balanced"]}),
    }
    fitted, results, trials = {}, {}, []
    for key, (estimator, params) in specs.items():
        preprocessing = ColumnTransformer([
            ("numeric", StandardScaler(), NUMERIC),
            ("program", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["course"]),
        ])
        pipe = Pipeline([("transform", preprocessing), ("classifier", estimator)])
        grid = {"classifier__" + k:v for k,v in params.items()}
        search = GridSearchCV(pipe, grid, cv=folds, scoring="f1_macro", refit=True, error_score="raise")
        with threadpool_limits(limits=1):
            search.fit(train_x, train_y)
        fitted[key] = search.best_estimator_
        assert fitted[key].classes_.tolist() == LABELS
        cv = search.cv_results_
        for i, combo in enumerate(cv["params"]):
            trials.append({"model":key, **{k.split("__")[1]:v for k,v in combo.items()},
                           "meanMacroF1":cv["mean_test_score"][i], "sd":cv["std_test_score"][i]})
        results[key] = {"label":NAMES[key], "cvMacroF1":search.best_score_,
                        "params":{k.split("__")[1]:v for k,v in search.best_params_.items()}}
    selected = max(results, key=lambda k:results[k]["cvMacroF1"])
    held = table.iloc[test].copy()
    with threadpool_limits(limits=1):
        predictions = {k:m.predict_proba(x.iloc[test]) for k,m in fitted.items()}
    for key,p in predictions.items():
        results[key].update(score(held.outcome, np.array(LABELS)[p.argmax(axis=1)]))
    counts = lambda s: {name:int(s.eq(name).sum()) for name in LABELS}
    metrics = {
        "labels": LABELS, "selected": selected, "models": results,
        "rows":len(table), "distinctProfiles":int(groups.nunique()),
        "trainCount":len(train), "testCount":len(test),
        "trainLabels":counts(train_y), "testLabels":counts(held.outcome),
        "benchmark":score(held.outcome,np.repeat(train_y.mode().iloc[0],len(held))),
        "programs":[{"id":int(c), "name":name, "trainCount":int((train_x.course==c).sum())}
                    for c,name in sorted(COURSES.items(),key=lambda item:item[1])],
    }
    return fitted, metrics, pd.DataFrame(trials), held, predictions

def export_weights(fitted):
    payload = {}
    for key, pipeline in fitted.items():
        prep = pipeline.named_steps["transform"].named_transformers_
        scaler = prep["numeric"]
        model = pipeline.named_steps["classifier"]
        state = {"mean":scaler.mean_.tolist(), "scale":scaler.scale_.tolist(),
                 "courses":prep["program"].categories_[0].tolist()}
        if key == "logistic":
            state.update(bias=model.intercept_.tolist(), weights=model.coef_.tolist())
        else:
            # Numeric thresholds and shrinkage-adjusted leaf values from scikit-learn 1.7.2.
            def tree_nodes(tree):
                return [{"v":float(n["value"])} if n["is_leaf"] else
                        {"f":int(n["feature_idx"]), "t":float(n["num_threshold"]),
                         "l":int(n["left"]), "r":int(n["right"])} for n in tree.nodes]
            state.update(bias=model._baseline_prediction.ravel().tolist(),
                         rounds=[[tree_nodes(tree) for tree in step] for step in model._predictors])
        payload[key] = state
    return payload

def write_json(path, obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n",
                    encoding="utf-8",newline="\n")

def train():
    data = load_data()
    fitted, metrics, trials, held, predicted = fit_experiment(data)
    folder = ROOT / "artifacts"
    folder.mkdir(exist_ok=True)
    examples = []
    # Only show cohorts with several identical profiles, preserving ambiguity in their outcomes.
    observed = held.groupby(INPUTS + ["outcome"]).size().unstack(fill_value=0)
    observed = observed.loc[observed.sum(axis=1)>=3, LABELS]
    for label in LABELS:
        subset = observed.loc[(observed[label]>0) & (observed.index.get_level_values("enrolled")>0)]
        for fields in subset.sum(axis=1).nlargest(2).index:
            if any(e["profile"]==dict(zip(INPUTS,fields)) for e in examples):
                continue
            examples.append({"profile":dict(zip(INPUTS,fields)),
                             "observed":{k:int(v) for k,v in observed.loc[fields].items()}})
    metrics["examples"] = examples
    write_json(folder/"metrics.json",metrics)
    write_json(folder/"model.json",export_weights(fitted))
    write_json(folder/"predictions.json",[
        {"profile":profile,"outcome":actual,
         "scores":{key:values[i].tolist() for key,values in predicted.items()}}
        for i,(profile,actual) in enumerate(zip(held[INPUTS].to_dict("records"),held.outcome))
    ])
    trials.to_csv(folder/"validation.csv",index=False,lineterminator="\n")
    print(json.dumps(metrics,ensure_ascii=False,indent=2))

if __name__ == "__main__":
    train()

