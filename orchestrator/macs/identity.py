"""Who this Nadir is for the other Macs: a certificate of its own, and a private key that never leaves (MLX-225)."""

from __future__ import annotations

import datetime
import hashlib
import os
import secrets
import ssl
import threading
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from django.conf import settings

from orchestrator import secret_store

_YEARS = 20
_lock = threading.Lock()


class LinkError(RuntimeError):
    """The reason, for the user."""


def _file() -> Path:
    return Path(settings.NADIR_HOME) / "data" / "link" / "identity.pem"


def _password() -> str:
    """The one of the private key. It is in the Keychain."""
    name = secret_store.LINK_KEY_NAME
    try:
        if not secret_store.is_configured(name):
            secret_store.store_secret(name, secrets.token_urlsafe(32))
            _file().unlink(missing_ok=True)  # Nobody can read it any more.
    except secret_store.SecretStoreError as error:
        raise LinkError(str(error)) from error
    value = secret_store.secret_value(name)
    if not value:
        raise LinkError("The key of this Mac cannot be read. Is the Keychain unlocked?")
    return value


def _ready() -> tuple[Path, str]:
    """The file of the identity, made at the first use, and its password."""
    with _lock:
        password, path = _password(), _file()
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            unfinished = path.with_suffix(".new")
            unfinished.unlink(missing_ok=True)
            with open(os.open(unfinished, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as file:
                file.write(_new_identity(password.encode()))
            unfinished.replace(path)
        return path, password


def _new_identity(password: bytes) -> bytes:
    key = ec.generate_private_key(ec.SECP256R1())
    # The same name for all: the name of the Mac would be readable on the network.
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "Nadir")])
    now = datetime.datetime.now(datetime.UTC)
    certificate = (
        x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1)).not_valid_after(now + datetime.timedelta(days=365 * _YEARS))
        .sign(key, hashes.SHA256())
    )
    return certificate.public_bytes(serialization.Encoding.PEM) + key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.BestAvailableEncryption(password),
    )


def own_certificate() -> str:
    return checked_certificate(_ready()[0].read_text(encoding="ascii"))


def checked_certificate(text: str) -> str:
    """The first certificate of a text, and nothing else of it.

    Raises:
        ValueError: there is none.
    """
    return x509.load_pem_x509_certificate(text.encode("ascii")).public_bytes(serialization.Encoding.PEM).decode("ascii")


def fingerprint(certificate: str) -> bytes:
    return hashlib.sha256(ssl.PEM_cert_to_DER_cert(certificate)).digest()


def tls(*, is_server: bool, peer: str | None = None) -> ssl.SSLContext:
    """TLS with the identity of this Mac. With ``peer``, only the owner of this certificate is accepted."""
    if peer == "":
        raise LinkError("This link has no certificate: end it, and link the Macs again.")
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER if is_server else ssl.PROTOCOL_TLS_CLIENT)
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    # The certificate says who it is. An address says nothing, and can change.
    context.check_hostname = False
    path, password = _ready()
    context.load_cert_chain(path, password=password)
    if peer is not None:
        context.load_verify_locations(cadata=peer)
        context.verify_mode = ssl.CERT_REQUIRED
    return context
