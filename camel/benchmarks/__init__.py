# ========= Copyright 2023-2024 @ CAMEL-AI.org. All Rights Reserved. =========
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ========= Copyright 2023-2024 @ CAMEL-AI.org. All Rights Reserved. =========

from .base import BaseBenchmark

__all__ = ["BaseBenchmark"]


def _register_optional_import(symbol_name: str, module_path: str) -> None:
    try:
        module = __import__(module_path, fromlist=[symbol_name])
        globals()[symbol_name] = getattr(module, symbol_name)
        __all__.append(symbol_name)
    except ModuleNotFoundError:
        pass


_register_optional_import(
    "DefaultGAIARetriever",
    "camel.benchmarks.gaia",
)
_register_optional_import(
    "GAIABenchmark",
    "camel.benchmarks.gaia",
)
_register_optional_import(
    "NexusBenchmark",
    "camel.benchmarks.nexus",
)
_register_optional_import(
    "APIBenchBenchmark",
    "camel.benchmarks.apibench",
)
_register_optional_import(
    "APIBankBenchmark",
    "camel.benchmarks.apibank",
)
_register_optional_import(
    "RAGBenchBenchmark",
    "camel.benchmarks.ragbench",
)
