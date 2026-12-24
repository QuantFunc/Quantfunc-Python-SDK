"""CLI LoRA, checkpoint, and FastCLIP conversion subcommands."""

from __future__ import annotations

import argparse
import getpass
import importlib
import inspect
import json
import math
import os
import platform
import re
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from quantfunc import __version__
from quantfunc.core.config import (
    DEFAULT_SERVER_URL,
    OFFLOAD_MODES,
    PARALLEL_STRATEGIES,
    REFINE_STEP_ANCHORS,
    _atomic_write_config_json,
    _normalize_plugin_promo_code,
    redact_api_key,
)
from quantfunc.native.errors import (
    _CODE_METADATA,
    _DEFAULT_ACCOUNT_URL,
    _DEFAULT_UPGRADE_URL,
    AuthError,
    console_safe,
    is_allowed_guidance_url,
    normalize_guidance_code,
    redact_auth_secrets,
    sanitize_guidance_text,
)

from quantfunc.core.lora import convert_lora_file
from . import diag_cmds as _diag
from . import engine_cmds as _eng


def _cmd_convert_lora(args: argparse.Namespace) -> int:
    in_path = Path(args.in_path)
    if not in_path.is_file():
        print(f"Input LoRA file not found: {in_path}", file=sys.stderr)
        return 1
    try:
        result = convert_lora_file(
            str(in_path),
            str(args.out_path),
            model_path=args.model_path,
        )
    except Exception as exc:
        print(f"LoRA conversion failed: {_diag._sanitize_text(str(exc))}", file=sys.stderr)
        return 1
    print(f"Converted LoRA written to: {result or args.out_path}")
    return 0

def _cmd_convert_checkpoint(args: argparse.Namespace) -> int:
    from quantfunc.core.checkpoint_convert import run_parsed_args

    return int(run_parsed_args(args))

def _cmd_clip_convert(args: argparse.Namespace) -> int:
    from quantfunc.tools.clip_convert import run_clip_convert_args

    return int(run_clip_convert_args(args))
