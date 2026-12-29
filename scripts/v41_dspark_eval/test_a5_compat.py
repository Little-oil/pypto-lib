# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU regression tests for the frozen A5 build and serving adapters."""

from contextlib import nullcontext
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts.v41_dspark_eval.runtime import _compile_incore, _text_only_megamoe
from scripts.v41_dspark_eval.serving_dump import _prefill_compiler


class BuildTests(unittest.TestCase):
    def test_direct_and_generated_megamoe_keep_traps_and_originals(self):
        with TemporaryDirectory() as tmp:
            kernels = Path(tmp)
            output = kernels / "build"
            output.mkdir()
            source = kernels / "megamoe.cpp"
            text = "            print_timeout();\n            trap();\n            print_timeout; \\\n            __trap();\n"
            source.write_text(text)
            entry = kernels / "entry.cpp"
            entry.write_text('#include "megamoe.cpp"\n')
            for path in (source, entry):
                self.assertEqual(_text_only_megamoe(path, kernels, output), output / path.name)
                result = (output / source.name).read_text()
                self.assertNotIn("print_timeout", result)
                self.assertIn("trap();", result)
                self.assertIn("(void)0; \\\n            __trap();", result)
                self.assertEqual(source.read_text(), text)
            self.assertEqual(entry.read_bytes(), (output / entry.name).read_bytes())
            entry.write_text('#include "other.cpp"\n')
            self.assertEqual(_text_only_megamoe(entry, kernels, output), entry)
            source.write_text("unknown handler")
            with self.assertRaisesRegex(ValueError, "timeout handler"):
                _text_only_megamoe(source, kernels, output)

    def test_retry_only_a5_incore_frontend_crash(self):
        crash = RuntimeError("clang frontend command failed with exit code 139")
        output = Mock()
        compiler = SimpleNamespace(platform="a5")
        cmd = ["ccec", "/tmp/idx_publish_pool_rows_0.cpp"]
        run = Mock(side_effect=[crash, b"image"])
        with self.assertWarnsRegex(RuntimeWarning, "frontend crashed"):
            self.assertEqual(_compile_incore(run, compiler, cmd, output, "Incore"), b"image")
        self.assertEqual(run.call_args_list[0], run.call_args_list[1])
        output.unlink.assert_called_once_with(missing_ok=True)
        for platform, label, args, exc in (
            ("a5", "Incore-link", cmd, crash), ("a2a3", "Incore", cmd, crash),
            ("a5", "Incore", cmd, RuntimeError("bad input")), ("a5", "Incore", ["ccec", "other.cpp"], crash),
        ):
            run = Mock(side_effect=exc)
            with self.assertRaises(RuntimeError):
                _compile_incore(run, SimpleNamespace(platform=platform), args, output, label)
            self.assertEqual(run.call_count, 1)

    def test_persistent_crash_propagates_after_last_attempt(self):
        run = Mock(side_effect=RuntimeError("clang frontend command failed with exit code 139"))
        cmd = ["ccec", "idx_publish_pool_rows.cpp"]
        with patch("scripts.v41_dspark_eval.runtime._POOL_ROW_ATTEMPTS", 2), self.assertWarns(RuntimeWarning):
            with self.assertRaisesRegex(RuntimeError, "139"):
                _compile_incore(run, SimpleNamespace(platform="a5"), cmd, Mock(), "Incore")
        self.assertEqual(run.call_count, 2)


class PrefillTests(unittest.TestCase):
    def test_reimport_at_prefill_width_then_restore_decode_even_on_failure(self):
        package = ModuleType("models.deepseek_v4_1_flash")
        config = SimpleNamespace(MOE_TOKENS=64)
        config.set_moe_tokens = lambda width: setattr(config, "MOE_TOKENS", width)
        topology = SimpleNamespace(tp=1, dp=8, world=8, lm_head_tp=8, local_capacity=4096)
        runner = SimpleNamespace(
            SegmentTopology=SimpleNamespace(for_decode=Mock(return_value=SimpleNamespace(local_capacity=64))),
            load_segment_modules=Mock(), _MAX_REQUESTS_PER_DP=16, _engram_projection_codegen=nullcontext,
        )
        compile_prefill = _prefill_compiler(runner, Mock())
        entry = SimpleNamespace(param_names=["tokens"])
        prefill = SimpleNamespace(CAPACITY=4096, RANKS=8, PREFILL_REQUEST_CAPACITY=16,
                                  MOE_TOKENS=4096, l3_prefill_fwd_dspark=entry)
        original = package.gate = object()
        old_argv = sys.argv

        def load(name):
            if name == package.__name__:
                return package
            self.assertEqual(name, package.__name__ + ".prefill_fwd")
            self.assertNotIn("gate", sys.modules)
            self.assertFalse(hasattr(package, "gate"))
            config.set_moe_tokens(int(sys.argv[sys.argv.index("--capacity") + 1]))
            sys.modules["gate"] = package.gate = object()
            return prefill

        with patch.dict(sys.modules, {"config": config, "gate": original}), patch("importlib.import_module", load):
            compiler = Mock()
            compiler.compile.return_value = "program"
            self.assertEqual(compile_prefill(compiler, ".", topology, dspark=True), ("program", ("tokens",)))
            compiler.compile.assert_called_once_with("v41_prefill_fwd_dspark", entry)
            prefill.MOE_TOKENS = 64
            with self.assertRaisesRegex(ValueError, "MoE extent"):
                compile_prefill(compiler, ".", topology, dspark=True)
            self.assertEqual(config.MOE_TOKENS, 64)
            self.assertIs(sys.modules["gate"], original)
            self.assertIs(package.gate, original)
            self.assertIs(sys.argv, old_argv)
