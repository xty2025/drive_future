"""Quarter-train scope and the real train/eval launcher/config seam."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess

from hydra import compose, initialize_config_dir
from hydra._internal.utils import get_args_parser
import numpy as np
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "navsim/planning/script/config"
spec = importlib.util.spec_from_file_location("build_navtrain_quarter", ROOT / "tools/build_navtrain_quarter.py")
quarter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(quarter)


def test_nested_selection_preserves_small_logs_and_four_scene_spacing():
    logs = np.asarray([f"log{n:02}" for n in range(1, 17) for _ in range(n)])
    times = np.asarray([t for n in range(1, 17) for t in range(n - 1, -1, -1)])
    half, chosen = quarter.nested_quarter(logs, times)
    assert chosen.sum() == (len(logs) + 3) // 4
    assert np.all(~chosen | half)
    assert chosen[0]
    assert set(logs[chosen]) == set(logs)
    assert np.array_equal(chosen, quarter.nested_quarter(logs, times)[1])
    for log in np.unique(logs):
        assert np.all(np.diff(np.sort(times[(logs == log) & chosen])) == 4)


def test_filter_writer_keeps_scientific_looking_hex_ids_as_strings(tmp_path):
    source, output = tmp_path / "source.yaml", tmp_path / "quarter.yaml"
    source.write_text("num_history_frames: 4\nlog_names: [a]\ntokens:  \n  - '123e456'\n")
    ids = ["123e456", "00000000", "01e00002", "true"]
    quarter.write_filter(source, output, ids)
    assert list(OmegaConf.load(output).tokens) == ids
    assert output.read_text().startswith(source.read_text().split("tokens:")[0])


def test_real_quarter_filter_retains_every_val_and_is_nested_in_half():
    def load(name):
        return OmegaConf.to_container(OmegaConf.load(CONFIG / f"common/train_test_split/scene_filter/{name}.yaml"), resolve=True)
    full, half, chosen = load("navtrain"), load("navtrain_half"), load("navtrain_quarter")
    split = quarter.half.read_yaml(CONFIG / "training/default_train_val_test_log_split.yaml")
    index = quarter.half.read_token_logs(ROOT.parent / "data/metric_cache_navtrain/metadata/metric_cache_navtrain_metadata_node_0.csv")
    ft, fv = quarter.half.split_tokens(full, split, index)
    ht, hv = quarter.half.split_tokens(half, split, index)
    qt, qv = quarter.half.split_tokens(chosen, split, index)
    assert (len(ft), len(ht), len(qt), len(qv)) == (85109, 42555, 21278, 18179)
    assert qv == hv == fv and not set(qt) & set(qv)
    assert set(qt) < set(ht) < set(ft)
    assert {index[t] for t in qt} == {index[t] for t in ft}
    assert {k: v for k, v in chosen.items() if k != "tokens"} == {k: v for k, v in full.items() if k != "tokens"}
    assert all(isinstance(t, str) for t in chosen["tokens"])


def test_quarter_and_full_use_identical_agents_except_scheduler_length():
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG / "training")):
        opts = ["train_test_split/scene_filter=all_scenes", "train_test_split_synthetic/scene_filter=all_scenes"]
        full = compose(config_name="gapfill_original_pretrained_rope", overrides=opts)
        chosen = compose(config_name="gapfill_quarter_a28", overrides=opts)
    assert chosen.runtime.training_data_scope == "navtrain_quarter"
    assert not chosen.runtime.validation_is_training_subset
    assert chosen.runtime.scheduler_dataset_size_from_data and chosen.agent.scheduler_args.dataset_size == 21278
    chosen.agent.scheduler_args.dataset_size = full.agent.scheduler_args.dataset_size
    assert OmegaConf.to_container(chosen.agent, resolve=False) == OmegaConf.to_container(full.agent, resolve=False)
    assert chosen.seed == full.seed == 2
    assert chosen.trainer.params == full.trainer.params
    assert chosen.agent.num_gpus == 64 and chosen.runtime.validation_fp32


def test_actual_quarter_train_launcher_blocks_scope_and_pretraining_overrides(tmp_path):
    # Capture the real shell chain's arguments, then run the actual Hydra
    # parser/composer. Config checks need no model/GPU-stack import or startup.
    fake = tmp_path / "python"
    fake.write_text("#!/usr/bin/python3\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n")
    fake.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith("DRIVOR_")}
    env.update(DRIVOR_PYTHON=str(fake), PYTHONPATH=str(ROOT) + ":" + str(ROOT / "nuplan-devkit"))
    run = subprocess.run(["bash", str(ROOT / "scripts/training/run_drivor_a28_quarter_train_eval.sh"),
        "seed=99", "auto_resume=true", "train_ckpt_path=/must_not_resume.ckpt", "runtime.require_resume=true",
        "train_test_split=navtrain", "agent.config.action_dit.pretrained_path=null",
        "agent.scheduler_args.dataset_size=85109", "--cfg", "job", "--resolve"],
        env=env, text=True, capture_output=True, timeout=15)
    assert run.returncode == 0, run.stderr
    args = json.loads(run.stdout)
    entry = args.index(str(ROOT / "navsim/planning/script/run_training.py"))
    parsed = get_args_parser().parse_args(args[entry + 1:])
    assert parsed.config_name == "gapfill_quarter_a28"
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG / "training")):
        cfg = compose(config_name=parsed.config_name, overrides=parsed.overrides)
    assert cfg.runtime.training_data_scope == "navtrain_quarter"
    assert cfg.agent.scheduler_args.dataset_size == 21278 and len(cfg.train_test_split.scene_filter.tokens) == 39457
    assert cfg.agent.config.action_dit.pretrained_path.endswith("ActionDiT_linear_interp_Wan22_alphascale_256hdim_1024ffn_3outdim.pt")
    assert cfg.trainer.params.num_nodes == 8 and cfg.trainer.params.devices == 8
    assert cfg.seed == 2 and cfg.trainer.params.precision == "bf16-mixed"
    assert not cfg.auto_resume and cfg.train_ckpt_path is None and not cfg.runtime.require_resume
