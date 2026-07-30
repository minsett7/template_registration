"""Generate the self-contained PP-DocLayoutV3 Google Colab notebook."""

from __future__ import annotations

import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = REPO_ROOT / "colab" / "PP_DocLayoutV3_Resume_T4_Stable.ipynb"


def markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.strip() + "\n"}


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.strip() + "\n",
    }


def main() -> int:
    cells = [
        markdown(
            r"""
# Fine-tune PP-DocLayoutV3 on the Burmese insurance-form dataset

This notebook resumes **PP-DocLayoutV3 end-to-end fine-tuning** on the
13-class Dataset v1 package from a checkpoint shared into a new Google Drive
account. It can also start a fresh full run when explicitly configured.

Expected dataset ZIP: `pp_doclayout_v3_final_647_v1.zip`

- Training: 647 pages — 7 real, 140 geometry-aware real variants, 500 procedural
- Validation: 2 untouched Fire Insurance pages
- Test: 4 untouched Health Insurance pages
- Classes: 13

This stable T4 edition uses one data-loader process, disables shared-memory
loading and VisualDL's per-iteration Drive writes, streams training logs live,
and saves a resumable checkpoint after every epoch.

Official references:

- [PP-DocLayoutV3 layout-analysis training tutorial](https://paddlepaddle.github.io/PaddleX/latest/en/module_usage/tutorials/ocr_modules/layout_analysis.html)
- [PaddleX installation and training plugins](https://paddlepaddle.github.io/PaddleX/3.5/en/installation/installation.html)
- [PaddleX common training parameters](https://paddlepaddle.github.io/PaddleX/3.7/en/module_usage/instructions/config_parameters_common.html)
- [PaddleX v3.6.1 source](https://github.com/PaddlePaddle/PaddleX/tree/v3.6.1)
"""
        ),
        markdown(
            r"""
## 0. Before running

1. In Colab, select **Runtime → Change runtime type → T4 GPU**.
2. Put `pp_doclayout_v3_final_647_v1.zip` in Google Drive, normally under
   `MyDrive/`. A Drive shortcut shared from another account is supported.
3. Put or shortcut the existing run folder at
   `MyDrive/pp_doclayout_v3_runs/full_pp_doclayout_v3_v1`.
4. Run cells in order.
5. Do not enable PaddleX dataset re-splitting. The form-family split is already
   frozen.

Training on free Colab can be interrupted. The notebook automatically selects
the newest complete `.pdparams` + `.pdopt` checkpoint pair and resumes toward
30 total epochs.
"""
        ),
        code(
            r"""
# Main user settings
from pathlib import Path

PADDLEX_TAG = "v3.6.1"
PADDLE_VERSION = "3.3.0"
PADDLE_CUDA_CHANNEL = "cu118"

USE_GOOGLE_DRIVE = True
DRIVE_ZIP_PATH = "/content/drive/MyDrive/pp_doclayout_v3_final_647_v1.zip"
DRIVE_RUN_ROOT = "/content/drive/MyDrive/pp_doclayout_v3_runs"

DATASET_NAME = "pp_doclayout_v3_final_647_v1"
DATASET_DIR = Path("/content/datasets") / DATASET_NAME
FORCE_REEXTRACT = False
VERIFY_MANIFEST_SHA256 = True

# This project already passed smoke training. Resume the full run by default.
TRAINING_PROFILE = "full"
CONFIRM_FULL_TRAINING = True
RUN_NAME = "full_pp_doclayout_v3_v1"

PROFILES = {
    "smoke": {
        "epochs": 1,
        "batch_size": 1,
        "learning_rate": 1.0e-5,
        "warmup_steps": 20,
        "save_interval": 1,
    },
    "full": {
        "epochs": 30,
        "batch_size": 1,
        "learning_rate": 2.5e-5,
        "warmup_steps": 100,
        "save_interval": 1,
    },
}

# Resume controls
# Leave RESUME_PATH empty to locate the newest complete checkpoint automatically.
RESUME_PATH = ""
AUTO_RESUME = True
REQUIRE_RESUME_CHECKPOINT = True
ALLOW_EXISTING_RUN_DIR = True

# Stable free-Colab data loading and logging.
T4_WORKER_NUM = 0
USE_SHARED_MEMORY = False
DISABLE_VISUALDL = True
TRAIN_LOG_INTERVAL = 10

assert TRAINING_PROFILE in PROFILES
if TRAINING_PROFILE == "full" and not CONFIRM_FULL_TRAINING:
    raise ValueError(
        "Set CONFIRM_FULL_TRAINING=True after the smoke profile succeeds."
    )
print("Selected profile:", TRAINING_PROFILE, PROFILES[TRAINING_PROFILE])
"""
        ),
        markdown("## 1. Verify the Colab GPU"),
        code(
            r"""
import os
import platform
import subprocess
import sys

print("Python:", sys.version)
print("Platform:", platform.platform())
subprocess.run(["nvidia-smi"], check=True)

gpu_name = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
    text=True,
).strip()
gpu_memory = int(
    subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0]
)
print(f"GPU: {gpu_name}; memory: {gpu_memory} MiB")
if gpu_memory < 14000:
    raise RuntimeError("This notebook expects a GPU with approximately 15 GB VRAM.")
"""
        ),
        markdown("## 2. Mount Drive or upload the dataset ZIP"),
        code(
            r"""
from pathlib import Path

if USE_GOOGLE_DRIVE:
    from google.colab import drive

    drive.mount("/content/drive")
    dataset_zip = Path(DRIVE_ZIP_PATH)
    if not dataset_zip.is_file():
        raise FileNotFoundError(
            f"Dataset ZIP not found: {dataset_zip}. "
            "Update DRIVE_ZIP_PATH in the settings cell."
        )
    run_root = Path(DRIVE_RUN_ROOT)
else:
    from google.colab import files

    uploaded = files.upload()
    if not uploaded:
        raise RuntimeError("No ZIP was uploaded.")
    uploaded_name = next(iter(uploaded))
    dataset_zip = Path("/content") / uploaded_name
    run_root = Path("/content/pp_doclayout_v3_runs")

run_root.mkdir(parents=True, exist_ok=True)
print("Dataset ZIP:", dataset_zip)
print("Run output root:", run_root)

expected_run_dir = run_root / RUN_NAME
if REQUIRE_RESUME_CHECKPOINT and not expected_run_dir.is_dir():
    raise FileNotFoundError(
        f"Shared run folder not found: {expected_run_dir}. "
        "Add the shared folder as a shortcut under DRIVE_RUN_ROOT."
    )

if expected_run_dir.is_dir():
    write_test = expected_run_dir / ".colab_write_test"
    try:
        write_test.write_text("write access verified\n", encoding="utf-8")
        write_test.unlink()
    except OSError as error:
        raise PermissionError(
            f"The mounted account cannot write to {expected_run_dir}. "
            "Share the folder with Editor permission."
        ) from error
    print("Run-folder write access verified:", expected_run_dir)

    if REQUIRE_RESUME_CHECKPOINT:
        early_resume_pairs = [
            path
            for path in expected_run_dir.rglob("*.pdparams")
            if "best_model" not in path.parts
            and path.with_suffix(".pdopt").is_file()
        ]
        if not early_resume_pairs:
            raise FileNotFoundError(
                f"No complete resume checkpoint pair under {expected_run_dir}."
            )
        print("Complete resume checkpoint pairs:", len(early_resume_pairs))
"""
        ),
        markdown("## 3. Extract the dataset safely"),
        code(
            r"""
import shutil
import zipfile
from pathlib import Path


def safe_extract(zip_path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    destination_resolved = destination.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        bad_member = archive.testzip()
        if bad_member:
            raise ValueError(f"ZIP CRC check failed for: {bad_member}")
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if destination_resolved not in target.parents and target != destination_resolved:
                raise ValueError(f"Unsafe ZIP member: {member.filename}")
        archive.extractall(destination)


required_train = DATASET_DIR / "annotations" / "instance_train.json"
if DATASET_DIR.exists() and FORCE_REEXTRACT:
    if DATASET_DIR.parent != Path("/content/datasets"):
        raise RuntimeError(f"Refusing to remove unexpected path: {DATASET_DIR}")
    shutil.rmtree(DATASET_DIR)

if not required_train.is_file():
    if DATASET_DIR.exists():
        raise RuntimeError(
            f"{DATASET_DIR} exists but is incomplete. "
            "Set FORCE_REEXTRACT=True to replace only this extracted dataset folder."
        )
    staging = Path("/content/dataset_extract_staging")
    if staging.exists():
        shutil.rmtree(staging)
    safe_extract(dataset_zip, staging)
    candidates = list(staging.rglob("annotations/instance_train.json"))
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected one instance_train.json in ZIP, found {len(candidates)}."
        )
    extracted_root = candidates[0].parent.parent
    DATASET_DIR.parent.mkdir(parents=True, exist_ok=True)
    if extracted_root == staging:
        staging.rename(DATASET_DIR)
    else:
        shutil.move(str(extracted_root), str(DATASET_DIR))
        shutil.rmtree(staging)

for relative in (
    "images",
    "images_mask",
    "annotations/instance_train.json",
    "annotations/instance_val.json",
    "annotations/instance_test.json",
    "package_manifest.json",
):
    path = DATASET_DIR / relative
    if not path.exists():
        raise FileNotFoundError(path)

print("Dataset extracted to:", DATASET_DIR)
"""
        ),
        markdown("## 4. Run the package integrity and class-distribution checks"),
        code(
            r"""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

EXPECTED_CLASSES = [
    "form_title",
    "section_header",
    "field_label",
    "instruction",
    "input_line",
    "text_input_box",
    "checkbox",
    "radio_button",
    "table",
    "table_header",
    "table_cell",
    "signature_area",
    "stamp_area",
]


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_coco(payload, split_name):
    categories = {int(c["id"]): c["name"] for c in payload["categories"]}
    assert list(categories.values()) == EXPECTED_CLASSES
    images = {int(image["id"]): image for image in payload["images"]}
    assert len(images) == len(payload["images"])
    annotation_ids = set()
    orders = defaultdict(list)
    counts = Counter({name: 0 for name in EXPECTED_CLASSES})
    for ann in payload["annotations"]:
        ann_id = int(ann["id"])
        assert ann_id not in annotation_ids
        annotation_ids.add(ann_id)
        image = images[int(ann["image_id"])]
        category_id = int(ann["category_id"])
        assert category_id in categories
        x, y, width, height = ann["bbox"]
        assert width > 0 and height > 0
        assert x >= 0 and y >= 0
        assert x + width <= image["width"] + 0.01
        assert y + height <= image["height"] + 0.01
        assert len(ann["segmentation"]) == 1
        assert len(ann["segmentation"][0]) >= 8
        orders[int(ann["image_id"])].append(int(ann["read_order"]))
        counts[categories[category_id]] += 1
    for image_id, values in orders.items():
        assert sorted(values) == list(range(len(values))), (split_name, image_id)
    return images, counts


annotations_dir = DATASET_DIR / "annotations"
train = load_json(annotations_dir / "instance_train.json")
validation = load_json(annotations_dir / "instance_val.json")
test = load_json(annotations_dir / "instance_test.json")
manifest = load_json(DATASET_DIR / "package_manifest.json")

train_images, train_counts = validate_coco(train, "train")
val_images, val_counts = validate_coco(validation, "validation")
test_images, test_counts = validate_coco(test, "test")

assert (len(train_images), len(train["annotations"])) == (647, 39543)
assert (len(val_images), len(validation["annotations"])) == (2, 156)
assert (len(test_images), len(test["annotations"])) == (4, 445)
assert manifest["audit"]["split_leakage_checks"] == "passed"

all_records = list(train_images.values()) + list(val_images.values()) + list(test_images.values())
assert len(all_records) == 653
assert len({record["file_name"] for record in all_records}) == 653

if VERIFY_MANIFEST_SHA256:
    expected_hashes = manifest["audit"]["checksums_sha256"]
    for index, record in enumerate(all_records, start=1):
        filename = record["file_name"]
        image_path = DATASET_DIR / "images" / filename
        mask_path = DATASET_DIR / "images_mask" / filename
        image_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
        mask_hash = hashlib.sha256(mask_path.read_bytes()).hexdigest()
        assert image_hash == mask_hash == expected_hashes[filename]
        if index % 100 == 0:
            print(f"Verified {index}/653 image/mask pairs")

print("Package integrity check passed.")
print("Train pages/annotations:", len(train_images), len(train["annotations"]))
print("Validation pages/annotations:", len(val_images), len(validation["annotations"]))
print("Test pages/annotations:", len(test_images), len(test["annotations"]))

print("\nClass distribution:")
print(f"{'id':>2}  {'class':<20} {'train':>7} {'val':>7} {'test':>7}")
for index, name in enumerate(EXPECTED_CLASSES, start=1):
    print(
        f"{index:>2}  {name:<20} "
        f"{train_counts[name]:>7} "
        f"{val_counts[name]:>7} "
        f"{test_counts[name]:>7}"
    )

missing_validation = [
    name for name in EXPECTED_CLASSES if val_counts[name] == 0
]
missing_test = [
    name for name in EXPECTED_CLASSES if test_counts[name] == 0
]
if missing_validation:
    print(
        "WARNING: validation has no examples for:",
        missing_validation,
        "These classes cannot receive a meaningful validation AP.",
    )
if missing_test:
    print(
        "WARNING: test has no examples for:",
        missing_test,
        "These classes cannot receive a meaningful test AP.",
    )
"""
        ),
        markdown(
            r"""
## 5. Install the pinned PaddlePaddle/PaddleX training stack

PP-DocLayoutV3 training uses the PaddleDetection plugin. The CUDA 11.8 wheel is
intentional: official PaddlePaddle documentation says the host CUDA toolkit
does not need to match the wheel; the NVIDIA driver must be sufficiently new.

This guarded cell first verifies the complete stack in a fresh subprocess. It
skips installation when the required versions are already healthy. On a new
Colab runtime it installs PaddlePaddle, PaddleX and PaddleDetection, replaces
Colab's conflicting CUDA PyTorch with CPU-only PyTorch, and pins compatible
NumPy/SciPy versions. PaddlePaddle remains the framework that uses the T4.

This cell can take several minutes on a new runtime.
"""
        ),
        code(
            r"""
import importlib.metadata
import os
import shutil
import subprocess
import sys
from pathlib import Path

PADDLEX_ROOT = Path("/content") / f"PaddleX_{PADDLEX_TAG.replace('.', '_')}"
os.environ["PADDLE_PDX_MODEL_SOURCE"] = "bos"

VERIFY_PROGRAM = r'''
import torch
import paddle
import ppdet

assert not torch.cuda.is_available(), (
    "PyTorch must be CPU-only in this Paddle training notebook."
)
assert paddle.__version__ == "3.3.0", paddle.__version__
assert paddle.is_compiled_with_cuda()
assert paddle.device.cuda.device_count() >= 1
print("PyTorch:", torch.__version__, "CUDA:", torch.cuda.is_available())
print("Paddle:", paddle.__version__, "CUDA devices:", paddle.device.cuda.device_count())
print("PaddleDetection:", ppdet.__file__)
paddle.utils.run_check()
'''


def verify_stack(show_output=True):
    result = subprocess.run(
        [sys.executable, "-c", VERIFY_PROGRAM],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if show_output:
        print(result.stdout)
    return result


initial_check = verify_stack(show_output=False)
source_ready = (PADDLEX_ROOT / ".git").is_dir()

if initial_check.returncode == 0 and source_ready:
    print("Compatible training stack already installed; skipping installation.")
    print(initial_check.stdout)
else:
    print("Installing or repairing the PP-DocLayoutV3 training stack.")
    if initial_check.stdout:
        print("Initial verification result:")
        print("\n".join(initial_check.stdout.splitlines()[-30:]))

    try:
        installed_paddle = importlib.metadata.version("paddlepaddle-gpu")
    except importlib.metadata.PackageNotFoundError:
        installed_paddle = None

    if installed_paddle != PADDLE_VERSION:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "uninstall",
                "-y",
                "paddlepaddle",
                "paddlepaddle-gpu",
            ],
            check=False,
        )
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                f"paddlepaddle-gpu=={PADDLE_VERSION}",
                "-i",
                (
                    "https://www.paddlepaddle.org.cn/packages/stable/"
                    f"{PADDLE_CUDA_CHANNEL}/"
                ),
            ]
        )
    else:
        print("PaddlePaddle GPU version is already correct:", installed_paddle)

    if not source_ready:
        if PADDLEX_ROOT.exists():
            shutil.rmtree(PADDLEX_ROOT)
        subprocess.check_call(
            [
                "git",
                "clone",
                "--branch",
                PADDLEX_TAG,
                "--depth",
                "1",
                "https://github.com/PaddlePaddle/PaddleX.git",
                str(PADDLEX_ROOT),
            ]
        )

    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-e", ".[base]"],
        cwd=PADDLEX_ROOT,
    )

    try:
        torch_version = importlib.metadata.version("torch").split("+")[0]
        torch_requirement = f"torch=={torch_version}"
    except importlib.metadata.PackageNotFoundError:
        torch_requirement = "torch"

    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--force-reinstall",
            "--no-cache-dir",
            "--no-deps",
            torch_requirement,
            "--index-url",
            "https://download.pytorch.org/whl/cpu",
        ]
    )

    numerical_pin_command = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--force-reinstall",
        "--no-cache-dir",
        "--no-deps",
        "numpy==1.26.4",
        "scipy==1.13.1",
    ]
    subprocess.check_call(numerical_pin_command)

    install_environment = os.environ.copy()
    install_environment["PADDLE_PDX_MODEL_SOURCE"] = "bos"
    attempts = [
        [
            "paddlex",
            "--install",
            "PaddleDetection",
            "--use_local_repos",
        ],
        [
            "paddlex",
            "--install",
            "PaddleDetection",
            "-y",
        ],
        [
            "paddlex",
            "--install",
            "PaddleDetection",
            "--platform",
            "gitee.com",
            "-y",
        ],
    ]
    install_result = None
    for command in attempts:
        print("Running:", " ".join(command))
        install_result = subprocess.run(
            command,
            cwd=PADDLEX_ROOT,
            env=install_environment,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        print(install_result.stdout)
        if install_result.returncode == 0:
            break

    if install_result is None or install_result.returncode != 0:
        log_path = Path("/content/paddledetection_install_error.txt")
        log_text = "" if install_result is None else install_result.stdout
        log_path.write_text(log_text, encoding="utf-8")
        tail = "\n".join(log_text.splitlines()[-150:])
        raise RuntimeError(
            "PaddleDetection installation failed. "
            f"Complete log: {log_path}\n\nLast 150 lines:\n{tail}"
        )

    # Plugin installation can resolve these packages again, so restore the pins.
    subprocess.check_call(numerical_pin_command)

    final_check = verify_stack(show_output=True)
    if final_check.returncode != 0:
        raise RuntimeError(
            "The training stack installed but final verification failed:\n"
            + final_check.stdout
        )

print("Training stack is ready.")
print("PaddleX source:", PADDLEX_ROOT)
"""
        ),
        markdown("## 6. Verify Paddle sees the T4"),
        code(
            r"""
import importlib.metadata
import paddle

print("PaddlePaddle:", paddle.__version__)
print("PaddleX:", importlib.metadata.version("paddlex"))
print("Compiled with CUDA:", paddle.is_compiled_with_cuda())
print("CUDA devices:", paddle.device.cuda.device_count())
paddle.utils.run_check()

if not paddle.is_compiled_with_cuda() or paddle.device.cuda.device_count() < 1:
    raise RuntimeError("PaddlePaddle cannot see the Colab GPU.")

CONFIG_PATH = (
    PADDLEX_ROOT
    / "paddlex"
    / "configs"
    / "modules"
    / "layout_analysis"
    / "PP-DocLayoutV3.yaml"
)
MAIN_PATH = PADDLEX_ROOT / "main.py"
assert CONFIG_PATH.is_file(), CONFIG_PATH
assert MAIN_PATH.is_file(), MAIN_PATH

print("Official configuration:", CONFIG_PATH)
print("-" * 80)
config_text = CONFIG_PATH.read_text(encoding="utf-8")
print(config_text)
if "pretrain_weight_path" not in config_text:
    raise RuntimeError("Official config does not expose pretrained weights.")
"""
        ),
        markdown(
            r"""
## 5A. Create the stable T4 backend configuration

The official PP-DocLayoutV3 backend requests 24 data-loader workers. That is
too aggressive for free Colab's CPU and system RAM and can leave training
blocked while GPU memory remains allocated. This cell creates a runtime-only
backend configuration with `worker_num: 0` and shared-memory loading disabled.

VisualDL is also disabled for training because it writes on every iteration.
The regular `train.log`, validation results and epoch checkpoints remain
enabled, while unbuffered console logging provides live progress.
"""
        ),
        code(
            r"""
from pathlib import Path

BACKEND_CONFIG_SOURCE = (
    PADDLEX_ROOT
    / "paddlex"
    / "repo_apis"
    / "PaddleDetection_api"
    / "configs"
    / "PP-DocLayoutV3.yaml"
)
STABLE_BACKEND_CONFIG = Path("/content/PP-DocLayoutV3_T4_stable.yaml")

if not BACKEND_CONFIG_SOURCE.is_file():
    raise FileNotFoundError(BACKEND_CONFIG_SOURCE)

backend_text = BACKEND_CONFIG_SOURCE.read_text(encoding="utf-8")
official_worker_setting = "worker_num: 24"
stable_worker_setting = f"worker_num: {T4_WORKER_NUM}"
official_shared_setting = "  use_shared_memory: true"
stable_shared_setting = (
    "  use_shared_memory: true"
    if USE_SHARED_MEMORY
    else "  use_shared_memory: false"
)

if backend_text.count(official_worker_setting) != 1:
    raise RuntimeError(
        "Expected exactly one official 'worker_num: 24' setting."
    )
if backend_text.count(official_shared_setting) != 1:
    raise RuntimeError(
        "Expected exactly one official shared-memory setting."
    )

print("Official worker_num: 24")
print("Official shared memory: True")

stable_backend_text = backend_text.replace(
    official_worker_setting,
    stable_worker_setting,
    1,
).replace(
    official_shared_setting,
    stable_shared_setting,
    1,
)
STABLE_BACKEND_CONFIG.write_text(
    stable_backend_text,
    encoding="utf-8",
)

verified_backend_text = STABLE_BACKEND_CONFIG.read_text(encoding="utf-8")
assert verified_backend_text.count(stable_worker_setting) == 1
assert verified_backend_text.count(stable_shared_setting) == 1
assert "!PiecewiseDecay" in verified_backend_text
assert "!LinearWarmup" in verified_backend_text

if DISABLE_VISUALDL:
    model_api_path = (
        PADDLEX_ROOT
        / "paddlex"
        / "repo_apis"
        / "PaddleDetection_api"
        / "instance_seg"
        / "model.py"
    )
    model_api_text = model_api_path.read_text(encoding="utf-8")
    enabled_signature = "        use_vdl: bool = True,\n"
    disabled_signature = "        use_vdl: bool = False,\n"
    train_method_text = model_api_text.split(
        "    def train(", 1
    )[1].split("    def evaluate(", 1)[0]
    if enabled_signature in train_method_text:
        model_api_path.write_text(
            model_api_text.replace(
                enabled_signature,
                disabled_signature,
                1,
            ),
            encoding="utf-8",
        )
    elif disabled_signature not in train_method_text:
        raise RuntimeError("Could not locate PaddleX's VisualDL training default.")
    patched_model_text = model_api_path.read_text(encoding="utf-8")
    patched_train_method = patched_model_text.split(
        "    def train(", 1
    )[1].split("    def evaluate(", 1)[0]
    assert disabled_signature in patched_train_method
    print("VisualDL per-iteration Drive writes: disabled")

print("Stable backend configuration:", STABLE_BACKEND_CONFIG)
print("worker_num:", T4_WORKER_NUM)
print("shared memory:", USE_SHARED_MEMORY)
"""
        ),
        markdown("## 7. Helper for official PaddleX commands"),
        code(
            r"""
import os
import queue
import signal
import subprocess
import sys
import threading
from pathlib import Path


def run_paddlex(mode, dataset_dir, output_dir, extra_overrides=None):
    overrides = [
        f"Global.mode={mode}",
        "Global.device=gpu:0",
        f"Global.dataset_dir={Path(dataset_dir)}",
        f"Global.output={Path(output_dir)}",
    ]
    overrides.extend(extra_overrides or [])
    command = [
        sys.executable,
        "-u",
        str(MAIN_PATH),
        "-c",
        str(CONFIG_PATH),
    ]
    for override in overrides:
        command.extend(["-o", override])
    print("Running command:")
    print(" ".join(command), flush=True)
    environment = dict(os.environ)
    environment["PADDLE_PDX_MODEL_SOURCE"] = "bos"
    environment["PYTHONUNBUFFERED"] = "1"

    process = subprocess.Popen(
        command,
        cwd=PADDLEX_ROOT,
        env=environment,
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    output_queue = queue.Queue()

    def relay_output():
        assert process.stdout is not None
        for line in process.stdout:
            output_queue.put(line)
        output_queue.put(None)

    relay_thread = threading.Thread(target=relay_output, daemon=True)
    relay_thread.start()
    stream_closed = False
    last_progress_line = None

    try:
        while not stream_closed or process.poll() is None:
            try:
                line = output_queue.get(timeout=5)
            except queue.Empty:
                # Fallback for nested runners that buffer their console output.
                if mode == "train":
                    train_log = Path(output_dir) / "train.log"
                    if train_log.is_file() and train_log.stat().st_size:
                        log_lines = train_log.read_text(
                            encoding="utf-8",
                            errors="ignore",
                        ).splitlines()
                        progress_lines = [
                            value for value in log_lines
                            if "Epoch:" in value
                        ]
                        if (
                            progress_lines
                            and progress_lines[-1] != last_progress_line
                        ):
                            last_progress_line = progress_lines[-1]
                            print(
                                "[live train.log]",
                                last_progress_line,
                                flush=True,
                            )
                continue

            if line is None:
                stream_closed = True
            else:
                if "Epoch:" in line:
                    last_progress_line = line.rstrip()
                print(line, end="", flush=True)

        return_code = process.wait()
    except KeyboardInterrupt:
        print(
            "\nInterrupt received. Stopping the complete PaddleX process group...",
            flush=True,
        )
        try:
            os.killpg(process.pid, signal.SIGINT)
            process.wait(timeout=15)
        except ProcessLookupError:
            pass
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=10)
        raise

    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, command)
    return return_code
"""
        ),
        markdown(
            r"""
## 8. Run PaddleX's official dataset checker

`CheckDataset.split.enable=False` is explicit so PaddleX cannot re-split or
rename our family-separated annotation files.
"""
        ),
        code(
            r"""
import json
from pathlib import Path

CHECK_OUTPUT = run_root / "dataset_check_v1"
run_paddlex(
    "check_dataset",
    DATASET_DIR,
    CHECK_OUTPUT,
    [
        "CheckDataset.convert.enable=False",
        "CheckDataset.split.enable=False",
    ],
)

result_files = list(CHECK_OUTPUT.rglob("check_dataset_result.json"))
if not result_files:
    # Some PaddleX versions place this result relative to the source tree.
    result_files = list(PADDLEX_ROOT.rglob("check_dataset_result.json"))
if not result_files:
    raise FileNotFoundError("PaddleX did not create check_dataset_result.json.")

check_result = json.loads(result_files[-1].read_text(encoding="utf-8"))
print(json.dumps(check_result, indent=2))
if not check_result.get("check_pass"):
    raise RuntimeError("Official PaddleX dataset validation did not pass.")
print("Official PaddleX dataset check passed.")
"""
        ),
        markdown(
            r"""
## 9. Train

The full profile uses conservative T4 settings:

- end-to-end pretrained fine-tuning;
- batch size 1;
- learning rate `2.5e-5`;
- 30 epochs;
- evaluation every epoch;
- checkpoint every epoch;
- zero multiprocessing data-loader workers;
- no shared-memory loader;
- live unbuffered log output.

The checkpoint locator excludes `best_model`, requires a matching optimizer
state, and interprets `Train.epochs_iters=30` as the total target rather than
30 additional epochs.
"""
        ),
        code(
            r"""
import json
from pathlib import Path

profile = PROFILES[TRAINING_PROFILE]
RUN_DIR = run_root / RUN_NAME

if RUN_DIR.exists() and not ALLOW_EXISTING_RUN_DIR and not RESUME_PATH:
    existing_results = list(RUN_DIR.rglob("train_result.json"))
    if existing_results:
        raise FileExistsError(
            f"Run output already exists: {RUN_DIR}. "
            "Choose another profile/output, set a valid RESUME_PATH, or "
            "explicitly set ALLOW_EXISTING_RUN_DIR=True."
        )
RUN_DIR.mkdir(parents=True, exist_ok=True)


def checkpoint_epoch(path: Path) -> int:
    for value in (path.stem, path.parent.name):
        if value.isdigit():
            return int(value)
    return -1


def complete_resume_checkpoints(run_dir: Path):
    candidates = []
    for weight in run_dir.rglob("*.pdparams"):
        if "best_model" in weight.parts:
            continue
        optimizer = weight.with_suffix(".pdopt")
        if optimizer.is_file():
            candidates.append(weight)
    return sorted(
        candidates,
        key=lambda path: (
            checkpoint_epoch(path),
            path.stat().st_mtime,
        ),
    )


train_result_path = RUN_DIR / "train_result.json"
if train_result_path.is_file():
    previous_result = json.loads(
        train_result_path.read_text(encoding="utf-8")
    )
    if previous_result.get("done_flag") is True:
        raise RuntimeError(
            f"{RUN_DIR} is already marked complete. Do not resume it."
        )

if RESUME_PATH:
    selected_resume = Path(RESUME_PATH)
elif AUTO_RESUME:
    resume_candidates = complete_resume_checkpoints(RUN_DIR)
    selected_resume = resume_candidates[-1] if resume_candidates else None
else:
    selected_resume = None

if REQUIRE_RESUME_CHECKPOINT and selected_resume is None:
    raise FileNotFoundError(
        f"No complete .pdparams + .pdopt checkpoint pair under {RUN_DIR}."
    )

if selected_resume is not None:
    if not selected_resume.is_file():
        raise FileNotFoundError(selected_resume)
    optimizer_path = selected_resume.with_suffix(".pdopt")
    if not optimizer_path.is_file():
        raise FileNotFoundError(optimizer_path)
    saved_epoch_index = checkpoint_epoch(selected_resume)
    completed_epochs = (
        saved_epoch_index + 1 if saved_epoch_index >= 0 else "unknown"
    )
    print("Selected resumable checkpoint:", selected_resume)
    print("Matching optimizer state:", optimizer_path)
    print("Completed epochs represented:", completed_epochs)
else:
    print("No resume checkpoint selected; starting from pretrained weights.")

train_overrides = [
    f"Train.basic_config_path={STABLE_BACKEND_CONFIG}",
    "Train.num_classes=13",
    f"Train.epochs_iters={profile['epochs']}",
    f"Train.batch_size={profile['batch_size']}",
    f"Train.learning_rate={profile['learning_rate']}",
    f"Train.warmup_steps={profile['warmup_steps']}",
    f"Train.log_interval={TRAIN_LOG_INTERVAL}",
    "Train.eval_interval=1",
    f"Train.save_interval={profile['save_interval']}",
]
if selected_resume is not None:
    train_overrides.append(f"Train.resume_path={selected_resume}")

print("Run directory:", RUN_DIR)
print("Overrides:", train_overrides)
print(
    "\nLive progress should appear as "
    "'Epoch: [N] [step/647]' every "
    f"{TRAIN_LOG_INTERVAL} steps.\n",
    flush=True,
)
run_paddlex("train", DATASET_DIR, RUN_DIR, train_overrides)
"""
        ),
        markdown(
            r"""
### Interruption recovery

If Colab disconnects, open this notebook again and rerun from section 0 through
section 9. Installation and extraction are guarded, and section 9 will select
the newest complete checkpoint automatically. A partially completed epoch is
repeated. Never select a checkpoint under `best_model` for resuming.

The status cell below is safe to run after training finishes or after an
interruption.
"""
        ),
        code(
            r"""
from datetime import datetime

status_checkpoints = complete_resume_checkpoints(RUN_DIR)
print("Complete resumable checkpoints:")
for checkpoint in status_checkpoints:
    modified = datetime.fromtimestamp(
        checkpoint.stat().st_mtime
    ).strftime("%Y-%m-%d %H:%M:%S")
    print(
        f"- {checkpoint.relative_to(RUN_DIR)} "
        f"(completed epoch {checkpoint_epoch(checkpoint) + 1}, {modified})"
    )

if train_result_path.is_file():
    current_result = json.loads(
        train_result_path.read_text(encoding="utf-8")
    )
    print("Training done_flag:", current_result.get("done_flag"))
"""
        ),
        markdown("## 10. Locate the best dynamic and inference models"),
        code(
            r"""
from pathlib import Path


def best_weight_in(run_dir: Path) -> Path:
    # Use the resumable training checkpoint. Its location allows PaddleX to
    # discover RUN_DIR/config.yaml and retain the custom class count.
    preferred_checkpoints = [
        run_dir / "best_model" / "best_model.pdparams",
        run_dir / "model_final" / "model_final.pdparams",
    ]
    for preferred in preferred_checkpoints:
        if preferred.is_file():
            return preferred
    candidates = list(run_dir.rglob("*.pdparams"))
    if not candidates:
        raise FileNotFoundError(f"No .pdparams weights found under {run_dir}")
    candidates.sort(
        key=lambda path: (
            path.name == "model.pdparams",
            "best_model" not in str(path),
            -path.stat().st_mtime,
        )
    )
    return candidates[0]


BEST_WEIGHT = best_weight_in(RUN_DIR)
print("Best dynamic weight:", BEST_WEIGHT)

preferred_inference = RUN_DIR / "best_model" / "inference"
if (preferred_inference / "inference.yml").is_file():
    INFERENCE_DIR = preferred_inference
else:
    EXPORT_DIR = RUN_DIR / "exported_best_model"
    run_paddlex(
        "export",
        DATASET_DIR,
        EXPORT_DIR,
        [f"Export.weight_path={BEST_WEIGHT}"],
    )
    inference_candidates = [
        path.parent for path in EXPORT_DIR.rglob("inference.yml")
    ]
    if not inference_candidates:
        raise FileNotFoundError("No exported inference.yml was produced.")
    INFERENCE_DIR = inference_candidates[0]

print("Inference model directory:", INFERENCE_DIR)
"""
        ),
        markdown("## 11. Evaluate the best checkpoint on validation"),
        code(
            r"""
VAL_EVAL_DIR = RUN_DIR / "evaluation_validation"
run_paddlex(
    "evaluate",
    DATASET_DIR,
    VAL_EVAL_DIR,
    [f"Evaluate.weight_path={BEST_WEIGHT}"],
)

evaluation_results = list(VAL_EVAL_DIR.rglob("evaluate_result.json"))
if evaluation_results:
    print(evaluation_results[-1].read_text(encoding="utf-8"))
"""
        ),
        markdown(
            r"""
## 12. Evaluate on the untouched Health test family

PaddleX evaluates `instance_val.json`, so this cell creates a temporary
test-as-validation view under `/content`. It does not modify the uploaded
dataset.
"""
        ),
        code(
            r"""
import os
import shutil
from pathlib import Path

TEST_VIEW = Path("/content/datasets/pp_doclayout_v3_test_as_val")
if TEST_VIEW.exists():
    shutil.rmtree(TEST_VIEW)
(TEST_VIEW / "annotations").mkdir(parents=True)
os.symlink(DATASET_DIR / "images", TEST_VIEW / "images", target_is_directory=True)
os.symlink(
    DATASET_DIR / "images_mask",
    TEST_VIEW / "images_mask",
    target_is_directory=True,
)
shutil.copy2(
    DATASET_DIR / "annotations" / "instance_train.json",
    TEST_VIEW / "annotations" / "instance_train.json",
)
shutil.copy2(
    DATASET_DIR / "annotations" / "instance_test.json",
    TEST_VIEW / "annotations" / "instance_val.json",
)

TEST_EVAL_DIR = RUN_DIR / "evaluation_test_health"
run_paddlex(
    "evaluate",
    TEST_VIEW,
    TEST_EVAL_DIR,
    [f"Evaluate.weight_path={BEST_WEIGHT}"],
)

test_results = list(TEST_EVAL_DIR.rglob("evaluate_result.json"))
if test_results:
    print(test_results[-1].read_text(encoding="utf-8"))
"""
        ),
        markdown("## 13. Predict one untouched test page and display the overlay"),
        code(
            r"""
import json
from pathlib import Path
from IPython.display import Image as DisplayImage, display

test_payload = json.loads(
    (DATASET_DIR / "annotations" / "instance_test.json").read_text(encoding="utf-8")
)
sample_path = DATASET_DIR / "images" / test_payload["images"][0]["file_name"]
PREDICT_DIR = RUN_DIR / "prediction_test_sample"
run_paddlex(
    "predict",
    DATASET_DIR,
    PREDICT_DIR,
    [
        f"Predict.model_dir={INFERENCE_DIR}",
        f"Predict.input={sample_path}",
        "Predict.batch_size=1",
    ],
)

rendered = [
    path
    for path in PREDICT_DIR.rglob("*")
    if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
]
print("Prediction outputs:", rendered)
if rendered:
    display(DisplayImage(filename=str(rendered[0])))
"""
        ),
        markdown("## 14. Plot logged losses when available"),
        code(
            r"""
import re
from pathlib import Path

import matplotlib.pyplot as plt

log_candidates = list(RUN_DIR.rglob("train.log"))
if not log_candidates:
    print("No train.log found.")
else:
    log_text = log_candidates[-1].read_text(encoding="utf-8", errors="ignore")
    metric_names = ["loss", "order_loss", "loss_bbox", "loss_giou", "loss_mask"]
    series = {}
    for metric in metric_names:
        values = [
            float(value)
            for value in re.findall(
                rf"(?:^|[\s,]){re.escape(metric)}[:=]\s*([0-9]+(?:\.[0-9]+)?)",
                log_text,
            )
        ]
        if values:
            series[metric] = values
    if not series:
        print("The log format did not contain recognized scalar loss fields.")
    else:
        plt.figure(figsize=(12, 5))
        for name, values in series.items():
            plt.plot(values, label=name, alpha=0.85)
        plt.xlabel("Logged training interval")
        plt.ylabel("Loss")
        plt.title(f"PP-DocLayoutV3 {TRAINING_PROFILE} training losses")
        plt.legend()
        plt.grid(alpha=0.25)
        plt.show()
"""
        ),
        markdown(
            r"""
## 15. Create a compact release ZIP

This keeps the exported inference model, best dynamic weights, run
configuration, metrics, and class mapping. It intentionally excludes redundant
intermediate checkpoints.
"""
        ),
        code(
            r"""
import json
import shutil
from pathlib import Path

RELEASE_DIR = Path("/content") / f"pp_doclayout_v3_{TRAINING_PROFILE}_release_v1"
if RELEASE_DIR.exists():
    shutil.rmtree(RELEASE_DIR)
RELEASE_DIR.mkdir(parents=True)

shutil.copytree(INFERENCE_DIR, RELEASE_DIR / "inference_model")
shutil.copy2(BEST_WEIGHT, RELEASE_DIR / "best_model.pdparams")

for filename in ("train_result.json", "train.log", "config.yaml"):
    candidates = list(RUN_DIR.rglob(filename))
    if candidates:
        shutil.copy2(candidates[-1], RELEASE_DIR / filename)

for label, directory in (
    ("validation", VAL_EVAL_DIR),
    ("test_health", TEST_EVAL_DIR),
):
    candidates = list(directory.rglob("evaluate_result.json"))
    if candidates:
        shutil.copy2(
            candidates[-1],
            RELEASE_DIR / f"evaluate_{label}.json",
        )

metadata = {
    "model": "PP-DocLayoutV3",
    "paddlex_tag": PADDLEX_TAG,
    "paddle_version": PADDLE_VERSION,
    "training_profile": TRAINING_PROFILE,
    "dataset": DATASET_NAME,
    "classes": [
        {"id": index + 1, "name": name}
        for index, name in enumerate(EXPECTED_CLASSES)
    ],
    "best_weight_source": str(BEST_WEIGHT),
}
(RELEASE_DIR / "model_metadata.json").write_text(
    json.dumps(metadata, indent=2),
    encoding="utf-8",
)

archive_base = Path("/content") / RELEASE_DIR.name
archive_path = Path(
    shutil.make_archive(str(archive_base), "zip", root_dir=RELEASE_DIR)
)
print("Release ZIP:", archive_path, archive_path.stat().st_size, "bytes")

if USE_GOOGLE_DRIVE:
    drive_release = run_root / archive_path.name
    shutil.copy2(archive_path, drive_release)
    print("Copied release ZIP to:", drive_release)
else:
    from google.colab import files

    files.download(str(archive_path))
"""
        ),
        markdown(
            r"""
## Recommended experiment sequence

1. Verify that section 9 selects the shared `0/0.pdparams` checkpoint and
   prints `Completed epochs represented: 1`.
2. Confirm live output begins at `Epoch: [1]`, the second epoch.
3. Let the full profile continue toward 30 total epochs. A numbered checkpoint
   is saved after every completed epoch.
4. Treat Fire validation AP as the checkpoint-selection metric.
5. Look at Health test metrics only after the full configuration is frozen.
6. Review prediction overlays. A high AP on only two validation pages is not
   sufficient evidence of broad real-form generalization.
7. Validation contains no `radio_button` or `stamp_area`, and test contains no
   `stamp_area`; AP for absent classes is not measurable in those splits.
"""
        ),
    ]

    # Install the numerical stack before the integrity cell imports pandas/NumPy.
    # This prevents Colab from retaining an already-imported NumPy module while
    # pip replaces its files on disk.
    integrity_index = next(
        index
        for index, cell in enumerate(cells)
        if cell["cell_type"] == "markdown"
        and cell["source"].startswith(
            "## 4. Run the package integrity and class-distribution checks"
        )
    )
    install_index = next(
        index
        for index, cell in enumerate(cells)
        if cell["cell_type"] == "markdown"
        and cell["source"].startswith(
            "## 5. Install the pinned PaddlePaddle/PaddleX training stack"
        )
    )
    helper_index = next(
        index
        for index, cell in enumerate(cells)
        if cell["cell_type"] == "markdown"
        and cell["source"].startswith("## 7. Helper for official PaddleX commands")
    )

    integrity_block = cells[integrity_index:install_index]
    install_and_verify_block = cells[install_index:helper_index]
    cells = (
        cells[:integrity_index]
        + install_and_verify_block
        + integrity_block
        + cells[helper_index:]
    )

    heading_replacements = {
        "## 5. Install the pinned PaddlePaddle/PaddleX training stack":
            "## 4. Install the pinned PaddlePaddle/PaddleX training stack",
        "## 6. Verify Paddle sees the T4":
            "## 5. Verify Paddle sees the T4",
        "## 4. Run the package integrity and class-distribution checks":
            "## 6. Run the package integrity and class-distribution checks",
    }
    for cell in cells:
        if cell["cell_type"] != "markdown":
            continue
        for old_heading, new_heading in heading_replacements.items():
            if cell["source"].startswith(old_heading):
                cell["source"] = cell["source"].replace(
                    old_heading, new_heading, 1
                )
                break

    notebook = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "name": "PP_DocLayoutV3_Resume_T4_Stable.ipynb",
                "provenance": [],
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"Wrote {len(cells)} cells to {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
