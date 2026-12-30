import hashlib
import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from imba.profiler import discover_local_models, recover_missing_model_config


class LocalModelDiscoveryTests(unittest.TestCase):
    def test_discovers_models_recursively_and_includes_model_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model_a = root / "nested" / "alpha"
            model_b = root / "beta"
            for model, weight in (
                (model_a, "model.safetensors"),
                (model_b, "pytorch_model.bin"),
            ):
                model.mkdir(parents=True)
                (model / "config.json").write_text(
                    json.dumps({"model_type": "llama"}),
                    encoding="utf-8",
                )
                (model / weight).write_bytes(b"weights")

            expected = sorted(
                [str(model_a.resolve()), str(model_b.resolve())],
                key=str.casefold,
            )
            self.assertEqual(discover_local_models(root), expected)
            self.assertEqual(discover_local_models(model_a), [str(model_a.resolve())])

    def test_lists_checkpoint_without_config_but_ignores_config_only_folder(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            no_config = root / "no-config"
            no_weights = root / "no-weights"
            no_model_type = root / "no-model-type"
            no_config.mkdir()
            (no_config / "model.safetensors").write_bytes(b"weights")
            no_weights.mkdir()
            (no_weights / "config.json").write_text(
                json.dumps({"model_type": "llama"}), encoding="utf-8"
            )
            no_model_type.mkdir()
            (no_model_type / "config.json").write_text(
                json.dumps({"architectures": ["LlamaForCausalLM"]}),
                encoding="utf-8",
            )
            (no_model_type / "model.safetensors").write_bytes(b"weights")

            self.assertEqual(
                discover_local_models(root),
                [str(no_config.resolve()), str(no_model_type.resolve())],
            )

    def test_missing_search_folder_raises_clear_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            missing = Path(temporary) / "missing"
            with self.assertRaises(FileNotFoundError):
                discover_local_models(missing)

    def test_recovers_exact_config_from_matching_huggingface_revision(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "model"
            model.mkdir()
            (model / "model.safetensors").write_bytes(b"weights")
            commit = "a" * 40
            config_bytes = json.dumps(
                {"model_type": "llama"},
                separators=(",", ":"),
            ).encode("utf-8")
            blob_id = hashlib.sha1(
                b"blob " + str(len(config_bytes)).encode("ascii") + b"\0" + config_bytes
            ).hexdigest()
            trees = model / ".cache" / "huggingface" / "trees"
            trees.mkdir(parents=True)
            (trees / f"{commit}.json").write_text(
                json.dumps({
                    "files": {
                        "config.json": {"size": len(config_bytes), "blob_id": blob_id}
                    }
                }),
                encoding="utf-8",
            )
            hub_cache = root / "hub"
            repository = hub_cache / "models--owner--model-name"
            refs = repository / "refs"
            refs.mkdir(parents=True)
            (refs / "main").write_text(commit, encoding="utf-8")

            with patch(
                "imba.profiler.urlopen",
                return_value=BytesIO(config_bytes),
            ) as urlopen:
                recovered, message = recover_missing_model_config(model, hub_cache)

            self.assertTrue(recovered)
            self.assertIn("owner/model-name", message)
            self.assertEqual(json.loads((model / "config.json").read_bytes()), {
                "model_type": "llama"
            })
            self.assertIn(f"owner/model-name/resolve/{commit}/config.json", urlopen.call_args.args[0].full_url)

    def test_does_not_save_unverified_config(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "model"
            model.mkdir()
            (model / "model.safetensors").write_bytes(b"weights")
            commit = "b" * 40
            trees = model / ".cache" / "huggingface" / "trees"
            trees.mkdir(parents=True)
            (trees / f"{commit}.json").write_text(
                json.dumps({
                    "files": {"config.json": {"size": 1, "blob_id": "wrong"}}
                }),
                encoding="utf-8",
            )
            repository = root / "hub" / "models--owner--model-name" / "refs"
            repository.mkdir(parents=True)
            (repository / "main").write_text(commit, encoding="utf-8")

            with patch(
                "imba.profiler.urlopen",
                return_value=BytesIO(b'{"model_type":"llama"}'),
            ):
                recovered, message = recover_missing_model_config(model, root / "hub")

            self.assertFalse(recovered)
            self.assertIn("does not match", message)
            self.assertFalse((model / "config.json").exists())


if __name__ == "__main__":
    unittest.main()
