"""Typed QuantFunc exception hierarchy, C-API status mapping, and console-safe output."""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, replace

from .capi import (
    QF_ERR_AUTH,
    QF_ERR_BACKEND,
    QF_ERR_BUFFER_TOO_SMALL,
    QF_ERR_BUSY,
    QF_ERR_CANCELLED,
    QF_ERR_INTERNAL,
    QF_ERR_INVALID_ARG,
    QF_ERR_IO,
    QF_ERR_OOM,
    QF_ERR_UNSUPPORTED,
    QF_OK,
)


def console_safe(text: str) -> str:
    """Escape characters that active stdout/stderr code pages cannot encode."""
    out = str(text)
    for stream in (sys.stdout, sys.stderr):
        enc = getattr(stream, "encoding", None)
        if enc:
            try:
                out = out.encode(enc, "backslashreplace").decode(enc)
            except LookupError:
                out = out.encode("ascii", "backslashreplace").decode("ascii")
    return out


class QuantFuncError(RuntimeError):
    """Base exception for QuantFunc native engine errors."""

    default_status_code: int | None = None

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        detail: str = "",
    ) -> None:
        self.status_code: int | None = self.default_status_code if status_code is None else int(status_code)
        self.detail: str = console_safe(detail) if detail else ""
        super().__init__(console_safe(message))


class InvalidArgError(QuantFuncError):
    """Status 1 (QF_ERR_INVALID_ARG): invalid argument, config, or bounds."""

    default_status_code = QF_ERR_INVALID_ARG


class BackendError(QuantFuncError):
    """Status 2 (QF_ERR_BACKEND): device runtime or kernel backend failure."""

    default_status_code = QF_ERR_BACKEND


class OutOfMemoryError(QuantFuncError):
    """Status 3 (QF_ERR_OOM): insufficient device or host memory."""

    default_status_code = QF_ERR_OOM


class EngineIOError(QuantFuncError):
    """Status 4 (QF_ERR_IO): checkpoint, plugin, or file I/O failure."""

    default_status_code = QF_ERR_IO


class InternalEngineError(QuantFuncError):
    """Status 5 (QF_ERR_INTERNAL): unexpected native engine internal failure."""

    default_status_code = QF_ERR_INTERNAL


class EngineBusyError(QuantFuncError):
    """Status 6 (QF_ERR_BUSY): engine session or resource is currently busy."""

    default_status_code = QF_ERR_BUSY


_DEFAULT_UPGRADE_URL = "https://www.quantfunc.com/#pricing"
_DEFAULT_ACCOUNT_URL = "https://www.quantfunc.com/account"
_DEFAULT_BILLING_URL = "https://www.quantfunc.com/account?tab=billing"
_DEFAULT_INSTALL_URL = "https://www.quantfunc.com/install"
_INVALID_API_KEY_PURCHASE_PHRASE = "purchase a valid license"
_INVALID_API_KEY_DEFAULT_MSG = (
    "Your QuantFunc API key is invalid or expired. "
    f"Please sign in on the QuantFunc website to {_INVALID_API_KEY_PURCHASE_PHRASE} or update your API key."
)
_EXPLICIT_KEY_CODE_RE = re.compile(r"(km_env_http|invalid_api_key)", re.IGNORECASE)
_NON_KEY_AUTH_EXCLUDE_RE = re.compile(
    r"(lic_file_security|km_need_key|timed\s*out|\btimeout\b|trial\s+expired|license\s+file)",
    re.IGNORECASE,
)
_EXPLICIT_INVALID_KEY_RE = re.compile(
    r"(http\s+401|\bstatus\s*=\s*401\b|\bunauthorized\b|"
    r"\b(?:invalid|expired|revoked)\s+api[\s_-]*key\b|"
    r"\bapi[\s_-]*key\b[^\n]{0,32}\b(?:is|has|was|been|already|appears)?\s*(?:not\s+valid|invalid|expired|revoked)\b)",
    re.IGNORECASE,
)
LORA_CONVERT_URL: str = "https://www.quantfunc.com/docs/lora-convert"
LORA_DOCS_HINT: str = f"See {LORA_CONVERT_URL}."
LORA_CONVERT_HINT: str = (
    f"See {LORA_CONVERT_URL} or run "
    "`quantfunc convert-lora --in <input.safetensors> --out <output.safetensors>`."
)

_ALLOWED_GUIDANCE_HOSTS: frozenset[str] = frozenset({"www.quantfunc.com", "quantfunc.com"})
_SAFE_URL_SUFFIX_RE = re.compile(r"[A-Za-z0-9._~/?#=&-]+", re.ASCII)
_GUIDANCE_CODE_RE = re.compile(r"^[A-Z0-9_]{1,64}$")
_GUIDANCE_ACTION_RE = re.compile(r"^[a-z0-9_-]{1,64}$")
_GUIDANCE_HEAD_RE = re.compile(
    r"^\[QF_GUIDANCE:([A-Z0-9_]{1,64})\]\s*(.*?)\s*\(pricing:\s*([^\s|]+)\s*\|\s*account:\s*(\S+?)\)(?:\s|$)",
    re.DOTALL,
)
_SPOOFED_GUIDANCE_RE = re.compile(r"\[QF_GUIDANCE:(?:[A-Z0-9_]{0,64}\]?)?", re.IGNORECASE)
_RAW_SECRET_RE = re.compile(r"qf_[0-9a-fA-F]{8,}")
_ANSI_ESC_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b[^\x1b\n]")
_CTRL_WS_RE = re.compile(r"[\r\n\t]+")
_CTRL_DROP_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")

_CODE_METADATA: dict[str, tuple[bool, str, str, str, str]] = {
    "TRIAL_EXPIRED_SUBSCRIBE_REQUIRED": (
        True,
        "subscribe_and_set_api_key",
        _DEFAULT_UPGRADE_URL,
        _DEFAULT_ACCOUNT_URL,
        "Your 7-day free trial has ended. Subscribe and configure an API key to continue.",
    ),
    "API_KEY_REQUIRED": (
        True,
        "set_api_key",
        _DEFAULT_UPGRADE_URL,
        _DEFAULT_ACCOUNT_URL,
        "An API key is required. Configure your API key to continue.",
    ),
    "INVALID_API_KEY": (
        True,
        "check_api_key",
        _DEFAULT_UPGRADE_URL,
        _DEFAULT_ACCOUNT_URL,
        _INVALID_API_KEY_DEFAULT_MSG,
    ),
    "SUBSCRIPTION_REQUIRED": (
        False,
        "subscribe",
        _DEFAULT_UPGRADE_URL,
        _DEFAULT_ACCOUNT_URL,
        "An active subscription is required to continue.",
    ),
    "SUBSCRIPTION_PAST_DUE": (
        False,
        "update_payment_method",
        _DEFAULT_UPGRADE_URL,
        _DEFAULT_BILLING_URL,
        "Your subscription payment is past due. Update your payment method to continue.",
    ),
    "MACHINE_LIMIT_REACHED": (
        False,
        "unbind_or_upgrade",
        _DEFAULT_UPGRADE_URL,
        _DEFAULT_ACCOUNT_URL,
        "Device limit reached for your plan. Unbind a device in your account portal or upgrade.",
    ),
    "UPGRADE_REQUIRED": (
        False,
        "upgrade_client",
        _DEFAULT_INSTALL_URL,
        _DEFAULT_ACCOUNT_URL,
        "Please upgrade your QuantFunc client and engine to continue.",
    ),
    "PRO_CARD_NOT_ALLOWED": (
        False,
        "upgrade",
        _DEFAULT_UPGRADE_URL,
        _DEFAULT_ACCOUNT_URL,
        "This workstation or professional GPU requires a Studio, Team, or Enterprise plan.",
    ),
    "GPU_COUNT_LIMIT_EXCEEDED": (
        False,
        "upgrade",
        _DEFAULT_UPGRADE_URL,
        _DEFAULT_ACCOUNT_URL,
        "This machine exceeds the GPU count limit for your current plan. Upgrade to continue.",
    ),
    "BINDING_OFFLINE_LOCKED": (
        False,
        "manage_devices",
        _DEFAULT_UPGRADE_URL,
        _DEFAULT_ACCOUNT_URL,
        "This device slot is locked for offline use. Manage devices in your account portal.",
    ),
    "K_SM120_USE_NVFP4": (
        False,
        "use_nvfp4",
        _DEFAULT_INSTALL_URL,
        _DEFAULT_ACCOUNT_URL,
        "Please select the NVFP4 checkpoint for RTX 50 / Blackwell (SM120) GPUs.",
    ),
    "TRIAL_ACCOUNT_LOGIN_REQUIRED": (
        True,
        "sign_in_and_set_api_key",
        _DEFAULT_UPGRADE_URL,
        _DEFAULT_ACCOUNT_URL,
        "Please sign in to your account and configure an API key to continue your free trial.",
    ),
    "EMAIL_VERIFICATION_REQUIRED": (
        False,
        "verify_email",
        _DEFAULT_UPGRADE_URL,
        _DEFAULT_ACCOUNT_URL,
        "Please verify your account email address before activating a trial.",
    ),
    "DISPOSABLE_EMAIL_NOT_ALLOWED": (
        False,
        "use_verified_email",
        _DEFAULT_UPGRADE_URL,
        _DEFAULT_ACCOUNT_URL,
        "Temporary or disposable email addresses are not eligible for free trials.",
    ),
    "LICENSE_USER_MISMATCH": (
        True,
        "check_api_key",
        _DEFAULT_UPGRADE_URL,
        _DEFAULT_ACCOUNT_URL,
        "This device license does not belong to the configured API key account.",
    ),
    "MACHINE_MISMATCH": (
        False,
        "manage_devices",
        _DEFAULT_UPGRADE_URL,
        _DEFAULT_ACCOUNT_URL,
        "This license does not match the current device.",
    ),
}


def is_allowed_guidance_url(url: str) -> bool:
    """Validate that a guidance URL strictly targets quantfunc.com HTTPS with a safe ASCII charset."""
    if not isinstance(url, str) or not (1 <= len(url) <= 256):
        return False
    if not url.startswith("https://"):
        return False
    rest = url[len("https://") :]
    cut = len(rest)
    for sep in ("/", "?", "#"):
        idx = rest.find(sep)
        if idx != -1 and idx < cut:
            cut = idx
    authority = rest[:cut]
    suffix = rest[cut:]
    if authority not in _ALLOWED_GUIDANCE_HOSTS:
        return False
    if not suffix:
        return True
    if _SAFE_URL_SUFFIX_RE.fullmatch(suffix) is None:
        return False
    if suffix.count("?") > 1 or suffix.count("#") > 1:
        return False
    q_idx = suffix.find("?")
    h_idx = suffix.find("#")
    if q_idx != -1 and h_idx != -1 and q_idx > h_idx:
        return False
    path_end = min(i for i in (q_idx, h_idx, len(suffix)) if i != -1)
    path = suffix[:path_end]
    if path and not path.startswith("/"):
        return False
    if ".." in path.split("/"):
        return False
    return True


def sanitize_guidance_url(url: str | None, *, default: str = _DEFAULT_ACCOUNT_URL) -> str:
    """Return ``url`` if whitelisted by ``is_allowed_guidance_url``, otherwise ``default``."""
    if isinstance(url, str) and is_allowed_guidance_url(url):
        return url
    return default


def redact_auth_secrets(text: str) -> str:
    """Redact API keys and strip ANSI/control characters from auth diagnostic strings."""
    cleaned = _ANSI_ESC_RE.sub(" ", str(text))
    cleaned = _CTRL_WS_RE.sub(" ", cleaned)
    cleaned = _CTRL_DROP_RE.sub("", cleaned)

    def _mask(match: re.Match[str]) -> str:
        tok = match.group(0)
        body = tok[3:]
        if len(body) > 8:
            return f"qf_{body[:4]}...{body[-4:]}"
        return "qf_***"

    return _RAW_SECRET_RE.sub(_mask, cleaned)


def sanitize_guidance_text(text: str) -> str:
    """Sanitize user-facing guidance text (redact secrets, strip ANSI/control & nested guidance tags)."""
    cleaned = redact_auth_secrets(text)
    cleaned = _SPOOFED_GUIDANCE_RE.sub("", cleaned)
    return " ".join(cleaned.split())


def normalize_guidance_code(raw_code: object) -> str:
    """Normalize a structured guidance error code to ``[A-Z0-9_]{1,64}`` or empty string."""
    if not isinstance(raw_code, str):
        return ""
    cand = raw_code.strip().upper()
    return cand if _GUIDANCE_CODE_RE.fullmatch(cand) else ""


def normalize_guidance_action(raw_action: object, *, default: str = "") -> str:
    """Normalize a structured guidance action token to ``[a-z0-9_-]{1,64}`` or ``default``."""
    if isinstance(raw_action, str):
        cand = raw_action.strip().lower()
        if _GUIDANCE_ACTION_RE.fullmatch(cand):
            return cand
    return default


@dataclass(frozen=True)
class AuthGuidance:
    """Structured authorization and subscription guidance parsed from native or HTTP responses."""

    error_code: str
    message: str
    upgrade_url: str
    account_url: str
    requires_api_key: bool = False
    action: str = ""


def parse_auth_guidance(detail: str) -> AuthGuidance | None:
    """Parse head-anchored ``[QF_GUIDANCE:...]`` text with strict URL whitelisting and secret redaction."""
    if not isinstance(detail, str):
        return None
    raw = detail.strip()
    m = _GUIDANCE_HEAD_RE.match(raw)
    if m is None:
        return None
    code = m.group(1)
    meta = _CODE_METADATA.get(code)
    if meta is not None:
        req_key, action, def_upgrade, def_account, def_msg = meta
    else:
        req_key, action, def_upgrade, def_account, def_msg = (
            False,
            "",
            _DEFAULT_UPGRADE_URL,
            _DEFAULT_ACCOUNT_URL,
            "Authorization notice.",
        )
    clean_msg = sanitize_guidance_text(m.group(2)) or def_msg
    safe_upgrade = sanitize_guidance_url(m.group(3).strip(), default=def_upgrade)
    safe_account = sanitize_guidance_url(m.group(4).strip(), default=def_account)
    return AuthGuidance(
        error_code=code,
        message=clean_msg,
        upgrade_url=safe_upgrade,
        account_url=safe_account,
        requires_api_key=req_key,
        action=action,
    )


class AuthError(QuantFuncError):
    """Status 7 (QF_ERR_AUTH): authorization, trial, or subscription entitlement failure."""

    default_status_code = QF_ERR_AUTH

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        detail: str = "",
        guidance: AuthGuidance | None = None,
        error_code: str = "",
        action: str = "",
        requires_api_key: bool | None = None,
        upgrade_url: str = "",
        account_url: str = "",
    ) -> None:
        clean_msg = redact_auth_secrets(message)
        clean_detail = redact_auth_secrets(detail) if detail else ""
        parsed = guidance if guidance is not None else parse_auth_guidance(detail or message)
        if parsed is not None:
            eff_code = error_code or parsed.error_code
            eff_action = action or parsed.action
            eff_req_key = parsed.requires_api_key if requires_api_key is None else bool(requires_api_key)
            eff_upgrade = sanitize_guidance_url(upgrade_url, default=parsed.upgrade_url) if upgrade_url else parsed.upgrade_url
            eff_account = sanitize_guidance_url(account_url, default=parsed.account_url) if account_url else parsed.account_url
        else:
            eff_code = normalize_guidance_code(error_code)
            eff_action = normalize_guidance_action(action)
            eff_req_key = bool(requires_api_key) if requires_api_key is not None else False
            eff_upgrade = sanitize_guidance_url(upgrade_url, default="") if upgrade_url else ""
            eff_account = sanitize_guidance_url(account_url, default="") if account_url else ""
        self.guidance: AuthGuidance | None = parsed
        self.error_code: str = eff_code
        self.action: str = eff_action
        self.requires_api_key: bool = eff_req_key
        self.upgrade_url: str = eff_upgrade
        self.account_url: str = eff_account
        super().__init__(clean_msg, status_code=status_code, detail=clean_detail)


QuantFuncAuthError = AuthError


class UnsupportedError(QuantFuncError):
    """Status 8 (QF_ERR_UNSUPPORTED): unsupported architecture, GPU, or configuration."""

    default_status_code = QF_ERR_UNSUPPORTED


class CancelledError(QuantFuncError):
    """Status 9 (QF_ERR_CANCELLED): operation cancelled by host callback."""

    default_status_code = QF_ERR_CANCELLED


class BufferTooSmallError(QuantFuncError):
    """Status 10 (QF_ERR_BUFFER_TOO_SMALL): caller-provided output buffer is too small."""

    default_status_code = QF_ERR_BUFFER_TOO_SMALL


class EngineNotInstallable(RuntimeError):
    """Raised when the current machine/platform cannot install a published engine build."""


STATUS_EXCEPTION_MAP: dict[int, type[QuantFuncError]] = {
    QF_ERR_INVALID_ARG: InvalidArgError,
    QF_ERR_BACKEND: BackendError,
    QF_ERR_OOM: OutOfMemoryError,
    QF_ERR_IO: EngineIOError,
    QF_ERR_INTERNAL: InternalEngineError,
    QF_ERR_BUSY: EngineBusyError,
    QF_ERR_AUTH: AuthError,
    QF_ERR_UNSUPPORTED: UnsupportedError,
    QF_ERR_CANCELLED: CancelledError,
    QF_ERR_BUFFER_TOO_SMALL: BufferTooSmallError,
}


def status_to_exception(
    status: int,
    context: str = "",
    detail: str = "",
) -> QuantFuncError | None:
    """Convert a qf_status_t integer to the corresponding QuantFuncError subclass (or None on QF_OK)."""
    code = int(status)
    if code == QF_OK:
        return None
    exc_cls = STATUS_EXCEPTION_MAP.get(code, QuantFuncError)
    prefix = f"{context} failed" if context else "QuantFunc native call failed"
    if code == QF_ERR_AUTH:
        guidance = parse_auth_guidance(detail)
        if guidance is not None:
            display_msg = guidance.message
            if (
                guidance.error_code == "INVALID_API_KEY"
                and display_msg != _INVALID_API_KEY_DEFAULT_MSG
                and _INVALID_API_KEY_DEFAULT_MSG not in display_msg
                and _INVALID_API_KEY_PURCHASE_PHRASE not in display_msg.lower()
            ):
                display_msg = f"{_INVALID_API_KEY_DEFAULT_MSG} ({display_msg})"
            effective_guidance = (
                replace(guidance, message=display_msg)
                if display_msg != guidance.message
                else guidance
            )
            sanitized_detail = console_safe(
                f"[QF_GUIDANCE:{effective_guidance.error_code}] {effective_guidance.message} "
                f"(pricing: {effective_guidance.upgrade_url} | account: {effective_guidance.account_url})"
            )
            message = f"{prefix} (status={code}): {sanitized_detail}"
            return AuthError(
                message,
                status_code=code,
                detail=sanitized_detail,
                guidance=effective_guidance,
            )
        clean_detail = (
            console_safe(redact_auth_secrets(detail)).strip() if detail else ""
        ) or "(none)"
        detail_suffix = f" ({clean_detail})" if clean_detail != "(none)" else ""
        if clean_detail != "(none)" and (
            _EXPLICIT_KEY_CODE_RE.search(clean_detail)
            or (
                not _NON_KEY_AUTH_EXCLUDE_RE.search(clean_detail)
                and _EXPLICIT_INVALID_KEY_RE.search(clean_detail)
            )
        ):
            base_auth_msg = _INVALID_API_KEY_DEFAULT_MSG
        else:
            base_auth_msg = "QuantFunc authorization failed."
        guidance_msg = (
            f"{base_auth_msg}{detail_suffix} "
            f"(pricing: {_DEFAULT_UPGRADE_URL} | account: {_DEFAULT_ACCOUNT_URL})"
        )
        message = f"{prefix} (status={code}): {guidance_msg}"
        return AuthError(message, status_code=code, detail=clean_detail)
    clean_detail = console_safe(detail) if detail else "(none)"
    message = f"{prefix} (status={code}): {clean_detail}"
    return exc_cls(message, status_code=code, detail=clean_detail)


def raise_for_status(status: int, context: str = "", detail: str = "") -> None:
    """Raise the mapped QuantFuncError if status != QF_OK."""
    exc = status_to_exception(status, context=context, detail=detail)
    if exc is not None:
        raise exc


__all__ = [
    "QuantFuncError",
    "InvalidArgError",
    "BackendError",
    "OutOfMemoryError",
    "EngineIOError",
    "InternalEngineError",
    "EngineBusyError",
    "AuthError",
    "QuantFuncAuthError",
    "AuthGuidance",
    "is_allowed_guidance_url",
    "sanitize_guidance_url",
    "redact_auth_secrets",
    "sanitize_guidance_text",
    "normalize_guidance_code",
    "normalize_guidance_action",
    "parse_auth_guidance",
    "UnsupportedError",
    "CancelledError",
    "BufferTooSmallError",
    "EngineNotInstallable",
    "STATUS_EXCEPTION_MAP",
    "status_to_exception",
    "raise_for_status",
    "console_safe",
    "LORA_CONVERT_URL",
    "LORA_DOCS_HINT",
    "LORA_CONVERT_HINT",
]
