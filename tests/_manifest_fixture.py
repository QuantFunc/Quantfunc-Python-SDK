"""Shared pure-stdlib Ed25519 signed-manifest test fixtures for manifest & installer suites."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from typing import Any

from quantfunc.native import installer as qf_inst

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "quantfunc" / "native" / "engine_manifest.json"

# RFC 8032 §7.1 official Ed25519 test vectors (TEST 1, TEST 2, TEST 3)
RFC8032_VECTORS: tuple[tuple[str, str, bytes, str], ...] = (
    (
        "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
        "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
        b"",
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
        "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
    ),
    (
        "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
        "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
        bytes.fromhex("72"),
        "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
        "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
    ),
    (
        "c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
        "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025",
        bytes.fromhex("af82"),
        "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac"
        "18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a",
    ),
)

TEST_ED25519_SEED: bytes = bytes.fromhex(RFC8032_VECTORS[0][0])
TEST_ED25519_PUB_HEX: str = RFC8032_VECTORS[0][1]
TEST_KEY_ID: str = "qf-manifest-ed25519-2026-v1"


def load_bundled_manifest() -> dict[str, Any]:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def load_bundled_manifest_version() -> str:
    return str(load_bundled_manifest()["engine_version"])


def ed25519_group_ops() -> tuple[int, int, tuple[int, int, int, int], Any, Any]:
    p = (1 << 255) - 19
    order_l = (1 << 252) + 27742317777372353535851937790883648493
    d = (-121665 * pow(121666, -1, p)) % p
    identity = (0, 1, 1, 0)

    def _pt_add(p1: tuple[int, int, int, int], p2: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        x1, y1, z1, t1 = p1
        x2, y2, z2, t2 = p2
        aa = ((y1 - x1) * (y2 - x2)) % p
        bb = ((y1 + x1) * (y2 + x2)) % p
        cc = (2 * d * t1 * t2) % p
        dd = (2 * z1 * z2) % p
        ee = (bb - aa) % p
        ff = (dd - cc) % p
        gg = (dd + cc) % p
        hh = (bb + aa) % p
        return ((ee * ff) % p, (gg * hh) % p, (ff * gg) % p, (ee * hh) % p)

    def _pt_mul(pt: tuple[int, int, int, int], scalar: int) -> tuple[int, int, int, int]:
        res = identity
        addend = pt
        k = scalar
        while k > 0:
            if k & 1:
                res = _pt_add(res, addend)
            addend = _pt_add(addend, addend)
            k >>= 1
        return res

    def _pt_encode(pt: tuple[int, int, int, int]) -> bytes:
        zi = pow(pt[2], -1, p)
        x = (pt[0] * zi) % p
        y = (pt[1] * zi) % p
        return (y | ((x & 1) << 255)).to_bytes(32, "little")

    by = (4 * pow(5, -1, p)) % p
    base_pt = qf_inst._ed25519_decode_point(by.to_bytes(32, "little"))
    assert base_pt is not None
    return p, order_l, base_pt, _pt_mul, _pt_encode


def ed25519_pubkey_from_seed(seed: bytes) -> bytes:
    assert len(seed) == 32
    _p, _l, base_pt, _pt_mul, _pt_encode = ed25519_group_ops()
    h = hashlib.sha512(seed).digest()
    a_bytes = bytearray(h[:32])
    a_bytes[0] &= 248
    a_bytes[31] &= 127
    a_bytes[31] |= 64
    scalar = int.from_bytes(a_bytes, "little")
    return _pt_encode(_pt_mul(base_pt, scalar))


def ed25519_sign(seed: bytes, msg: bytes) -> bytes:
    assert len(seed) == 32
    _p, order_l, base_pt, _pt_mul, _pt_encode = ed25519_group_ops()
    h = hashlib.sha512(seed).digest()
    a_bytes = bytearray(h[:32])
    a_bytes[0] &= 248
    a_bytes[31] &= 127
    a_bytes[31] |= 64
    scalar = int.from_bytes(a_bytes, "little")
    prefix = h[32:]
    pubkey = _pt_encode(_pt_mul(base_pt, scalar))
    r = int.from_bytes(hashlib.sha512(prefix + msg).digest(), "little") % order_l
    r_enc = _pt_encode(_pt_mul(base_pt, r))
    k = int.from_bytes(hashlib.sha512(r_enc + pubkey + msg).digest(), "little") % order_l
    s_val = (r + k * scalar) % order_l
    return r_enc + s_val.to_bytes(32, "little")


def make_signed_envelope(
    manifest_doc: dict[str, Any],
    seed: bytes = TEST_ED25519_SEED,
    *,
    key_id: str = TEST_KEY_ID,
    signed_at_utc: str = "2026-04-20T12:00:00Z",
) -> bytes:
    raw_manifest = json.dumps(manifest_doc, indent=2, sort_keys=False).encode("utf-8")
    sig = ed25519_sign(seed, qf_inst._MANIFEST_SIGNING_DOMAIN + raw_manifest)
    envelope = {
        "schema": 1,
        "alg": "ed25519",
        "domain": "QF-ENGINE-MANIFEST-V2",
        "key_id": key_id,
        "signed_at_utc": signed_at_utc,
        "manifest_sha256": hashlib.sha256(raw_manifest).hexdigest(),
        "sig_hex": sig.hex(),
        "manifest_b64": base64.b64encode(raw_manifest).decode("ascii"),
    }
    return json.dumps(envelope, indent=2).encode("utf-8")


def make_signed_manifest_doc(
    *,
    version: str,
    plat_key: str,
    plat_subdir: str,
    cuda: int,
    gpu_set: str,
    sms: list[int],
    host_name: str,
    host_bytes: bytes,
    kernel_name: str,
    kernel_bytes: bytes,
    r2_base: str = "https://releases.quantfunc.com/engine",
    min_sdk: str = "0.0.08",
    win_auth_required: bool = False,
) -> dict[str, Any]:
    return {
        "schema": 2,
        "status": "RELEASED",
        "engine_version": version,
        "min_comfy_version": "0.0.08",
        "min_sdk_version": min_sdk,
        "release_tag": f"engine-{version}",
        "release_notes_url": f"{r2_base}/{version}/RELEASE_NOTES.md",
        "sets": {gpu_set: list(sms)},
        "sources": {
            "r2_base": r2_base,
            "cn_base": None,
            "mirror_order": {"global": ["r2"], "cn": ["cn", "r2"]},
        },
        "windows_authenticode": {
            "required": win_auth_required,
            "subject_org": "MYNDEER LLC",
            "require_chain": True,
            "require_timestamp": True,
        },
        "platforms": {
            plat_key: {
                "cuda_majors": {
                    str(cuda): {
                        "host": {
                            "filename": host_name,
                            "asset_name": f"quantfunc-{version}-{plat_key}-cu{cuda}-{host_name}",
                            "rel_path": f"{version}/{plat_subdir}/{host_name}",
                            "sha256": hashlib.sha256(host_bytes).hexdigest(),
                            "size_bytes": len(host_bytes),
                        },
                        "kernels": {
                            gpu_set: {
                                "filename": kernel_name,
                                "asset_name": f"quantfunc-{version}-{plat_key}-{gpu_set}-cu{cuda}-{kernel_name}",
                                "rel_path": f"{version}/{plat_subdir}/{gpu_set}/{kernel_name}",
                                "sha256": hashlib.sha256(kernel_bytes).hexdigest(),
                                "size_bytes": len(kernel_bytes),
                            }
                        },
                    }
                }
            }
        },
    }
