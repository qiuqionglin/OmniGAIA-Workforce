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

from .graph_storages.base import BaseGraphStorage
from .key_value_storages.base import BaseKeyValueStorage
from .key_value_storages.in_memory import InMemoryKeyValueStorage
from .key_value_storages.json import JsonStorage
from .vectordb_storages.base import (
    BaseVectorStorage,
    VectorDBQuery,
    VectorDBQueryResult,
    VectorRecord,
)

__all__ = [
    "BaseKeyValueStorage",
    "InMemoryKeyValueStorage",
    "JsonStorage",
    "VectorRecord",
    "BaseVectorStorage",
    "VectorDBQuery",
    "VectorDBQueryResult",
    "BaseGraphStorage",
]


def _register_optional_import(symbol_name: str, import_fn) -> None:
    try:
        globals()[symbol_name] = import_fn()
        __all__.append(symbol_name)
    except ModuleNotFoundError:
        pass


_register_optional_import(
    "NebulaGraph",
    lambda: __import__(
        "camel.storages.graph_storages.nebula_graph",
        fromlist=["NebulaGraph"],
    ).NebulaGraph,
)
_register_optional_import(
    "Neo4jGraph",
    lambda: __import__(
        "camel.storages.graph_storages.neo4j_graph",
        fromlist=["Neo4jGraph"],
    ).Neo4jGraph,
)
_register_optional_import(
    "Mem0Storage",
    lambda: __import__(
        "camel.storages.key_value_storages.mem0_cloud",
        fromlist=["Mem0Storage"],
    ).Mem0Storage,
)
_register_optional_import(
    "RedisStorage",
    lambda: __import__(
        "camel.storages.key_value_storages.redis",
        fromlist=["RedisStorage"],
    ).RedisStorage,
)
_register_optional_import(
    "QdrantStorage",
    lambda: __import__(
        "camel.storages.vectordb_storages.qdrant",
        fromlist=["QdrantStorage"],
    ).QdrantStorage,
)
_register_optional_import(
    "MilvusStorage",
    lambda: __import__(
        "camel.storages.vectordb_storages.milvus",
        fromlist=["MilvusStorage"],
    ).MilvusStorage,
)
_register_optional_import(
    "TiDBStorage",
    lambda: __import__(
        "camel.storages.vectordb_storages.tidb",
        fromlist=["TiDBStorage"],
    ).TiDBStorage,
)
_register_optional_import(
    "OceanBaseStorage",
    lambda: __import__(
        "camel.storages.vectordb_storages.oceanbase",
        fromlist=["OceanBaseStorage"],
    ).OceanBaseStorage,
)
