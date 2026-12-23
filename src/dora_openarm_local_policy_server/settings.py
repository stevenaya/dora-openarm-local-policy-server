# Copyright 2026 Enactic, Inc.
#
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

"""Startup settings of a node, from its arguments, environment and experiment file.

A node's settings class derives from `NodeSettings`. Each setting is taken from
the first of these that has it:

1. the node's command-line arguments, such as ``--fps 60``;
2. its environment variables, the settings class's prefix and the upper-cased
   name, such as ``CAMERA_FPS=60``;
3. the experiment file that ``OPENARM_CONFIG`` names, under ``nodes:`` and the
   node's id in the dataflow;
4. the default in the settings class.

A structured setting is JSON in an argument or variable, or YAML in the file.
"""

import os
import re

from pydantic import ValidationError
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
    SettingsError,
    YamlConfigSettingsSource,
)

EXPERIMENT_VAR = "OPENARM_CONFIG"


class SettingsUnusable(ValueError):
    """The node's settings are missing or not valid."""


class NodeSettings(BaseSettings):
    """Settings read from arguments, environment variables and the experiment file."""

    # Unknown settings are errors: pydantic-settings forbids them by default.
    model_config = SettingsConfigDict(
        frozen=True,
        env_nested_delimiter="__",
        cli_kebab_case=True,
        # A flag alone turns it on: --log rather than --log true.
        cli_implicit_flags=True,
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls,
        init_settings,
        env_settings,
        dotenv_settings,
        file_secret_settings,
    ):
        """Environment variables, then the experiment file.

        pydantic-settings puts the command-line arguments before all of them.
        """
        sources = [init_settings, env_settings]
        path = os.environ.get(EXPERIMENT_VAR)
        if path:
            sources.extend(_experiment_section(settings_cls, path))
        return tuple(sources)


def _experiment_section(settings_cls, path):
    """Return the node's section as a source; none when the file gives the node nothing."""
    if not os.path.isfile(path):
        raise SettingsUnusable(f"{EXPERIMENT_VAR}={path}: no such file")
    section = f"nodes.{_node_id(path)}"
    try:
        return [
            YamlConfigSettingsSource(
                settings_cls, yaml_file=path, yaml_config_section=section
            )
        ]
    except KeyError:
        return []


def _node_id(path):
    found = re.search(
        r"^node_id: *(\S+)", os.environ.get("DORA_NODE_CONFIG", ""), re.MULTILINE
    )
    if found is None:
        raise SettingsUnusable(
            f"{EXPERIMENT_VAR}={path} is set, but the node runs outside a Dora "
            "dataflow and has no node id to look up"
        )
    return found.group(1)


def load(settings_cls, args=None):
    """Read and check the settings; ``args``: the command line, default sys.argv."""
    try:
        return settings_cls(_cli_parse_args=True if args is None else args)
    except ValidationError as error:
        lines = "\n".join(_describe(item) for item in error.errors())
        raise SettingsUnusable(f"Invalid {settings_cls.__name__}:\n{lines}") from None
    except SettingsError as error:
        raise SettingsUnusable(f"{settings_cls.__name__}: {error}") from None


def _describe(item):
    key = ".".join(str(part) for part in item["loc"])
    if item["type"] == "missing":
        return f"  {key}: required, and given nowhere"
    if item["type"] == "extra_forbidden":
        return f"  {key}: unknown setting"
    return f"  {key}: {item['msg']} (got {item['input']!r})"
