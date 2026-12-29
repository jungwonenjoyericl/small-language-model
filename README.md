# Small Language Model

A Python and PyTorch learning project for building a character-level language model from scratch. The current pipeline turns raw text into batches of next-character examples and computes token-plus-position embeddings. Causal self-attention is the next milestone. Training, validation metrics, and text generation are still planned.

## Quick start

For a containerized CPU run, skip the virtual environment and use [Docker Compose](#run-with-docker-compose).

For a native run, start from the repository root. Create a Python virtual environment and install the dependencies. Python 3.12 was used to verify the example below.

**Linux and macOS (Bash or Zsh)**

On Arch Linux, if Python is missing, install it while updating the system:

```bash
sudo pacman -Syu python
```

Once Python is available, set up the project environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

See the [ArchWiki virtual environment guide](https://wiki.archlinux.org/title/Python/Virtual_environment) for more details on Arch Linux.

**Windows (PowerShell)**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Keep using the same environment by running the activation command in each new terminal. After dependency changes, rerun the install command. Run `deactivate` to leave the environment.

### Run the TinyShakespeare example

```bash
python src/main.py
```

The example runs on CPU using the included [TinyShakespeare text](data/raw/TinyShakespeare.txt). Expect a quiet exit on success. Each run rewrites `data/processed/TinyShakespeare_train.npy` and `data/processed/TinyShakespeare_val.npy`, then computes and discards embeddings for each training batch.

### Run with Docker Compose

With Docker and the Compose plugin running, use the repository root as the working directory.

```bash
docker compose run --build --rm model
```

The first build downloads Python 3.12 and the CPU dependencies. The command runs the same `src/main.py` example as the native setup. It exits quietly after computing embeddings. Run it again after editing `src/` so Docker picks up your changes.

Compose mounts `data/raw/` read-only and runs the example without network access. The container runs as the `model` user. Two named volumes persist after the container exits.

| Volume | Container path | Contents |
| --- | --- | --- |
| `processed` | `/app/data/processed` | Training and validation arrays. Each run replaces the volume’s copies and leaves the repository’s `.npy` files untouched. |
| `checkpoints` | `/app/checkpoints` | Reserved for future training. The current example writes no checkpoints. |

Check the saved arrays from a fresh container.

```bash
docker compose run --rm model ls -lh data/processed
```

The image uses [requirements.txt](requirements.txt) with [Docker-only version constraints](docker-constraints.txt) for the direct dependencies. For the optional TinyStories download, use the [native setup](#optional-dataset).

## How it works

1. [`tokenizer.py`](src/tokenizer.py) builds a vocabulary from the sorted unique characters in the text, including whitespace, and assigns each character an integer ID.
2. [`data_loader.py`](src/data_loader.py) writes the first 90% of the token IDs to the training split and the remainder to validation. It memory-maps the training file to read batches on demand. In each example, the target sequence starts one character after the input.
3. [`model.py`](src/model.py) adds the token embedding for each ID to the embedding for its position within the sequence. With the defaults in [`config.py`](src/config.py), a full input batch of 64 sequences of 128 tokens becomes a tensor of shape `[64, 128, 32]`. The final axis holds the 32 embedding values at each position.

[`src/main.py`](src/main.py) runs the full pipeline. See the [architecture and learning notes](ARCHITECTURE_AND_LEARNING_NOTES.md) for a worked input/target example, an embedding test, and the [self-attention milestone](https://github.com/jungwonenjoyericl/small-language-model/issues/5).

## Optional dataset

Run `python data/dataset.py` from the repository root to download the full TinyStories training split from Hugging Face into `data/raw/TinyStories.txt`. This replaces any existing file at that path. To use it in the pipeline, change `file_path` in [`src/main.py`](src/main.py) to select TinyStories.
