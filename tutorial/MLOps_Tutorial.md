# MLOps Session 2 Tutorial: Reproducibility and Experiment Tracking

By the end of this tutorial, any result of your project can be replayed from a Git commit, a data version and a configuration.

## Before you start

The tutorial builds on project provided as a starter kit. You will add four things to it: DVC for the data, Hydra for the parameters, MLflow for the experiments, and a registered model.

```
data/raw/credit.csv --(dvc add / push)--> local folder ~/dvc-storage
credit.csv.dvc ------(git commit)-------> GitHub
configs/default.yaml --(Hydra)--> python -m mlproject.train
      └--> MLflow run: params, metrics, tags (git SHA + data hash)
      └--> Registered model “credit-default” with an alias
```

### Get the starter kit

The kit is the starter kit project : a `mlproject` package (data loading, features, training, evaluation), tests, a `configs/default.yaml` file, a `Makefile`, Docker files for MLflow and a CI workflow. You start from it instead of from your own Session 1 repository.

1. Download and unzip `mlops-starter-kit.zip` , then enter the folder.

2. Create an **empty** repository on your GitHub account (no README, no `.gitignore`), then publish the kit:
   
   ```bash
   git init -b main
   git add -A
   git commit -m "chore: start from the session 1 starter kit"
   git remote add origin https://github.com/<your-user>/<your-repository>.git
   git push -u origin main
   ```

3. Install the project and check that everything works:
   
   ```bash
   pip install -e ".[dev,tracking]"
   make test
   python -m mlproject.train --smoke
   ```

4. Make sure Docker is running, and download the images once with `make pull`.

5. Create a branch for the tutorial:
   
   ```bash
   git switch -c feat/session-tracking
   ```

**Checkpoint:** the tests pass, the smoke training prints metrics, and your repository is visible on GitHub. Work in a pair: one drives, the other navigates, and you swap regularly.

> **Rule for the whole tutorial:** machine-specific settings and secrets never go in Git. Each time a step asks you to check `git status`, this rule is what you are checking.

## Part 1: start MLflow and generate the dataset

Start the tracking server:

```bash
make up
```

Open http://localhost:5000. You should see the MLflow experiments page, almost empty. That is the only service you need: your data will live in a plain folder on your laptop.

> **Port 5000 already in use?** On macOS, the AirPlay Receiver often takes it (System Settings, General, AirDrop & Handoff). Turn it off, or run `docker compose --profile tracking down` if an old container is still running. Another option is to map MLflow to port 5001 in `docker-compose.yml` and use `http://localhost:5001` everywhere below.

Then generate the full dataset. It is not committed to Git:

```bash
make data
ls -lh data/raw/credit.csv
```

**Checkpoint:** the MLflow page opens, and `data/raw/credit.csv` exists (10,000 rows).

## Part 2: version the data with DVC

Git is bad at large files. DVC keeps a tiny text file (a hash and a size) in Git, and stores the real data in a separate place called the remote.

### 2.1 Initialize DVC and track the dataset

```bash
dvc init
git commit -m "chore: init dvc"
dvc add data/raw/credit.csv
cat data/raw/credit.csv.dvc        # a tiny text file: a hash and a size
git status                         # the CSV does not appear, the pointer does
```

### 2.2 Declare the remote

The remote is a folder on your laptop. Its path is specific to your machine, so you declare it in a local file that Git ignores (`--local`):

```bash
mkdir -p ~/dvc-storage
dvc remote add -d --local storage ~/dvc-storage
cat .dvc/config.local              # the remote is declared here
git status                         # Git does not list this file
```

### 2.3 Commit the pointer, then push the data

```bash
git add data/raw/credit.csv.dvc data/raw/.gitignore
git commit -m "data: track credit dataset with DVC"
dvc push
ls -R ~/dvc-storage                # your data, stored under a hash-based path
```

> **If `git add` refuses a file:** your `.gitignore` must contain the lines `!data/raw/*.dvc` and `!data/raw/.gitignore`. The latest version of the template has them.

### 2.4 Prove that you can restore the data

```bash
rm data/raw/credit.csv
rm -rf .dvc/cache                  # otherwise DVC restores from its local cache, not from the remote
dvc pull
ls -lh data/raw/                   # the file is back
```

**Checkpoint:** the CSV is restored from the remote folder, `git status` is clean, and no machine-specific path appears in any file tracked by Git.

## Part 3: move the parameters to Hydra

Goal: nothing that changes the result is hard-coded in the training code. Seed, test size, hyperparameters and paths all come from `configs/default.yaml`.

### 3.1 Read the configuration file

Open `configs/default.yaml`. It already holds the seed, the data settings, the model hyperparameters and the MLflow settings:

```yaml
seed: 42

data:
  raw_path: data/raw/credit.csv
  sample_path: data/sample/credit_sample.csv
  target: default
  test_size: 0.2

model:
  n_estimators: 200
  max_depth: 8

mlflow:
  tracking_uri: http://localhost:5000
  experiment_name: credit-default
```

Search your code for any number or path that still lives in Python (`grep -rn "random_state\|n_estimators\|max_depth\|test_size" src/`). Each one must be read from this file.

### 3.2 Turn the training script into a Hydra application

The starter kit's `src/mlproject/train.py` uses `argparse` and saves a `joblib` file. **Replace its whole content** with this Hydra version. The training logic stays in `src/mlproject/training.py`, which you do not touch:

```python
import hydra
from omegaconf import DictConfig, OmegaConf

from mlproject.training import fit_and_evaluate


@hydra.main(version_base=None, config_path="../../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    config = OmegaConf.to_container(cfg, resolve=True)
    result = fit_and_evaluate(config)
    print({k: round(v, 4) for k, v in result.metrics.items()})


if __name__ == "__main__":
    main()
```

Two details matter here:

- `config_path` is relative to the file that defines the function. From `src/mlproject/train.py`, the `configs/` folder at the repository root is `../../configs`.
- `fit_and_evaluate` must receive the configuration and use it, instead of its own constants.

### 3.3 Run it and override a value

```bash
python -m mlproject.train
python -m mlproject.train model.max_depth=12
```

The second command changes one parameter without touching any file. Hydra saves the exact configuration of every run in the `outputs/` folder, in `.hydra/config.yaml`: open one and check that `max_depth` is 12.

### 3.4 Keep Hydra's output folders out of Git

Add `outputs/` and `multirun/` to `.gitignore`, then check `git status`.

**Checkpoint:** both commands run, the second clearly uses `max_depth=12`, and `git status` does not list `outputs/`.

> **If Hydra cannot find the primary config:** check `config_path`, and check that the package is installed in editable mode (`pip install -e .`).

## Part 4: track experiments with MLflow

Every run must be comparable (same split, same metrics) and traceable (you know which code and which data produced it).

### 4.1 Write two small helpers

Create `src/mlproject/tracking.py`. The first helper reads the current Git commit, the second reads the data hash that DVC already wrote in the pointer file, and the third flattens nested parameters such as `model.max_depth`:

```python
import hashlib
import re
import subprocess
from pathlib import Path


def git_sha() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "no-git"


def data_hash(path: str) -> str:
    """md5 recorded by DVC in the pointer file, or the md5 of the file itself as a fallback."""
    pointer = Path(path + ".dvc")
    if pointer.exists():
        match = re.search(r"md5:\s*([0-9a-f]{32})", pointer.read_text())
        if match:
            return match.group(1)
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def flatten(d: dict, prefix: str = "") -> dict:
    flat: dict = {}
    for key, value in d.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, prefix=f"{name}."))
        else:
            flat[name] = value
    return flat
```

Add a small test for `flatten` in `tests/`, for example `flatten({"model": {"max_depth": 6}}) == {"model.max_depth": 6}`.

### 4.2 Log the run

Update `main()` in `train.py`. The tracking URI and the experiment name come from the configuration, never from the code:

```python
import mlflow
from mlflow.models import infer_signature

from mlproject.tracking import data_hash, flatten, git_sha


@hydra.main(version_base=None, config_path="../../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    config = OmegaConf.to_container(cfg, resolve=True)

    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)

    with mlflow.start_run():
        mlflow.log_params(flatten(config))
        mlflow.set_tags({"git_sha": git_sha(), "data_hash": data_hash(cfg.data.raw_path)})

        result = fit_and_evaluate(config)
        mlflow.log_metrics(result.metrics)

        mlflow.sklearn.log_model(
            result.model,
            artifact_path="model",
            signature=infer_signature(result.X_train, result.model.predict(result.X_train)),
            input_example=result.X_train.head(3),
        )

    print({k: round(v, 4) for k, v in result.metrics.items()})
```

In the starter kit, `fit_and_evaluate` already returns the fitted model, the training features and the metrics (`roc_auc`, `pr_auc`, `accuracy`), measured on the same stratified split for every run. Read `training.py` to see how the seed and the split come from the configuration.

Run it once and open http://localhost:5000: you should see one run with its parameters, metrics, two tags and a model artifact.

> **If MLflow warns about `artifact_path`:** the argument of `mlflow.sklearn.log_model` depends on your MLflow version. Read the warning, and use `name="model"` if your version asks for it.

### 4.3 Run several experiments in one command

Hydra's multi-run (`-m`) launches one run per combination:

```bash
python -m mlproject.train -m model.max_depth=4,8,12 model.n_estimators=100,300
```

This gives six runs, all in the same experiment.

### 4.4 Compare the runs in the MLflow interface

1. Open the `credit-default` experiment and sort the runs by `roc_auc`.
2. Select three runs and click **Compare**.
3. Open the best run and look at its parameters, metrics, tags and model artifact.

**Checkpoint:** six runs in the same experiment, each with the tags `git_sha` and `data_hash`, and you can say which run is the best and why.

## Part 5: register a model and load it by alias

A registered model has a name, numbered versions and aliases. The alias (for example `champion`) is a movable label: the serving code asks for `champion` and never needs to know the version number.

### 5.1 Register the best model

You have two options. In the MLflow interface, open the best run, then Artifacts, then the model, then **Register model**, and choose the name `credit-default`. Or let the code do it, driven by a configuration flag. First add two keys to the `mlflow:` section of `configs/default.yaml`:

```yaml
  registered_model_name: credit-default
  register: false
```

Then, in `log_model`, add:

```python
registered_model_name=cfg.mlflow.registered_model_name if cfg.mlflow.register else None,
```

and run the best configuration again with the flag turned on:

```bash
python -m mlproject.train model.max_depth=12 model.n_estimators=300 mlflow.register=true
```

### 5.2 Add the alias

In the **Models** page, open `credit-default`, open the version you chose, and add the alias `champion`.

### 5.3 Load the model by alias

Create `scripts/load_champion.py`:

```python
import mlflow
import pandas as pd

mlflow.set_tracking_uri("http://localhost:5000")
model = mlflow.pyfunc.load_model("models:/credit-default@champion")

rows = pd.read_csv("data/sample/credit_sample.csv").drop(columns=["default"]).head(5)
print("Predictions:", model.predict(rows))
```

```bash
python scripts/load_champion.py
```

**Checkpoint:** the script prints predictions for five rows of `data/sample/credit_sample.csv`. The tracking URI must be set before the model is loaded.

## Part 6: prove reproducibility on a fresh clone

Your partner plays the role of a new colleague who has only what is in GitHub. First commit and push your work:

```bash
git add -A
git commit -m "feat: hydra config, mlflow tracking, model registry"
git push -u origin feat/session2-tracking
```

Then, in a new folder:

1. Note the `git_sha` tag and the parameters of the run you want to replay, in the MLflow interface.

2. Clone your repository into a new folder, check out the branch, and install it:
   
   ```bash
   git clone <your-repository-url> replay && cd replay
   git switch feat/session2-tracking
   pip install -e ".[dev,tracking]"
   ```

3. Restore the data. The remote is not in Git, so declare it first on this new clone:
   
   ```bash
   dvc remote add -d --local storage ~/dvc-storage
   dvc pull
   ```

4. Check out the commit recorded in the `git_sha` tag: `git checkout <git_sha>`.

5. Run the same command with the same overrides, for example `python -m mlproject.train model.max_depth=12 model.n_estimators=300`.

6. Compare the metrics with the original run in MLflow.

**Checkpoint:** the metrics are the same, up to tiny numerical differences. If they differ, find which of the five suspects changed: code, data, parameters, environment or randomness. The tags and the saved Hydra configuration are what let you check each one.

> **Both clones are on the same laptop:** the remote folder is shared by both because it sits in your home directory. On two different laptops, copy the `~/dvc-storage` folder (for example with a USB drive) or ask your instructor for a shared folder.

## 



### 7.4 Going further

- Add a second model, for example logistic regression, as a Hydra config group, and compare both in MLflow.
- Create a second data version with `dvc add`, and move between versions with `git checkout` and `dvc checkout`.
- Log a plot (ROC curve or feature importance) as an artifact.
- 
