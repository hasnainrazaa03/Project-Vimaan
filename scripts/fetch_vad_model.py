"""Download the speech detector the wake word uses (Silero VAD, MIT licence,
2.2 MB) into ML/models/vad/, verifying SHA-256s. scripts/install_plugin.py then
ships it to X-Plane with its licence.

Only two files are taken from the pinned silero-vad wheel on PyPI: the
TorchScript model (``silero_vad/data/silero_vad.jit``) and its LICENSE. None of
the package's code is installed or run; the voice worker loads the model with
the torch it already has (vimaan_nlu.wake_word.SileroVad).

Usage::

    python scripts/fetch_vad_model.py
"""

from __future__ import annotations

import hashlib
import io
import os
import ssl
import sys
import urllib.request
import zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VERSION = "6.3"
URL = (
    "https://files.pythonhosted.org/packages/45/e4/"
    "5b8e7edbd7dd64c56a5f2b6794cef3479a9cf6953cd369386a94e5a45f21/"
    f"silero_vad-{VERSION}-py3-none-any.whl"
)
WHEEL_SHA256 = (
    "4ac390372ab796e13051684f3f61bb87e2ee49ed947626285f4d55a19e6a3b90"  # pragma: allowlist secret
)
MODEL_SHA256 = (
    "07b3e9d41c520f59db3ca3f38fb944eb87e641bc3108ba14254f062b3fd9b24a"  # pragma: allowlist secret
)
# wheel member -> file in DEST
MEMBERS = {
    "silero_vad/data/silero_vad.jit": "silero_vad.jit",
    f"silero_vad-{VERSION}.dist-info/licenses/LICENSE": "LICENSE",
}
DEST = os.path.join(ROOT, "ML", "models", "vad")


def _tls() -> ssl.SSLContext:
    """Verified TLS; certifi's CA bundle when installed (a python.org Python on
    macOS ships without one until "Install Certificates" is run)."""
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


def main() -> int:
    model = os.path.join(DEST, "silero_vad.jit")
    if os.path.isfile(model) and os.path.isfile(os.path.join(DEST, "LICENSE")):
        print(f"already present: {model}")
        return 0
    print(f"downloading {URL} ...")
    with urllib.request.urlopen(URL, timeout=120, context=_tls()) as resp:
        data = resp.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != WHEEL_SHA256:
        print(f"ERROR: checksum mismatch ({digest}), not installing", file=sys.stderr)
        return 1
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        files = {name: zf.read(member) for member, name in MEMBERS.items()}
    if hashlib.sha256(files["silero_vad.jit"]).hexdigest() != MODEL_SHA256:
        print("ERROR: model checksum mismatch, not installing", file=sys.stderr)
        return 1
    os.makedirs(DEST, exist_ok=True)
    for name, content in files.items():
        with open(os.path.join(DEST, name), "wb") as fh:
            fh.write(content)
    print(f"installed {model} (Silero VAD {VERSION}, MIT licence: {DEST}/LICENSE)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
