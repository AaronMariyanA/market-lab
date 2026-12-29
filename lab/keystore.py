"""Where the broker keys and the day's logins are kept: the Mac's Keychain or the Windows Credential Manager.

They are read once when the dashboard starts and then kept in memory. Only when the computer has no such safe place
(some Linux systems) are they written to data/settings.json, readable by your user only, and the page says so.
Any program running as you can still ask for them: the Keychain protects them from being copied, backed up or
shared by accident, not from harmful software on your own computer."""
import json
import threading

SERVICE = "Market Lab"
PART = 1000                          # the Windows store takes 2,560 bytes an entry (two bytes a letter)
_LOCK = threading.RLock()
_MEM = {"loaded": False, "data": {}, "parts": 0, "error": None}


class Unavailable(ValueError):
    """There is a safe place, but it did not open."""


def _ring():
    """The computer's own key store, or None. Never one of keyring's plain-file or do-nothing stand-ins."""
    try:
        import keyring
        k = keyring.get_keyring()
        name = f"{type(k).__module__}.{type(k).__name__}"
    except Exception:
        return None
    if name.startswith("keyring.backends.chainer."):
        k = next((b for b in k.backends if _known(b)), None)
        return k
    return k if _known(k) else None


def _known(k):
    return type(k).__module__ in ("keyring.backends.macOS", "keyring.backends.Windows", "keyring.backends.SecretService", "keyring.backends.kwallet")


def place():
    """'keychain' or 'file'."""
    return "file" if _ring() is None else "keychain"


def _get(k, name):
    try:
        return k.get_password(SERVICE, name)
    except Exception as e:
        raise Unavailable(f"Your computer's key store did not open ({type(e).__name__}). Allow Market Lab to use it, then try again.") from None


def _fetch(k):
    n = _get(k, "keys")
    if n is None:
        return {}, 0
    try:
        gen, count = n.split(":")
        text = "".join(_get(k, f"keys-{gen}-{i}") or "" for i in range(int(count)))
        return json.loads(text), int(count)
    except Unavailable:
        raise
    except Exception:
        raise Unavailable("The keys saved in your computer's key store are damaged. Delete your keys on this page and save them again.") from None


def load(again=False):
    """Everything saved, as {broker: {...}, "sessions": {...}}. A refusal is remembered, so the computer does not
    ask for permission every few seconds; again=True asks once more."""
    with _LOCK:
        if _MEM["error"] and not again:
            raise Unavailable(_MEM["error"])
        if not _MEM["loaded"]:
            try:
                d, n = _fetch(_ring())
            except Unavailable as e:
                _MEM["error"] = str(e)
                raise
            _MEM.update(loaded=True, data=d, parts=n, error=None)
        return json.loads(json.dumps(_MEM["data"]))


def save(d):
    """Write everything, read it back, and only then drop the earlier copy."""
    k = _ring()
    with _LOCK:
        if _MEM["loaded"] and d == _MEM["data"]:
            return
        old = _get(k, "keys")
        gen = "b" if (old or "").startswith("a:") else "a"
        text = json.dumps(d)
        parts = [text[i:i + PART] for i in range(0, len(text), PART)]
        try:
            for i, p in enumerate(parts):
                k.set_password(SERVICE, f"keys-{gen}-{i}", p)
            if any(k.get_password(SERVICE, f"keys-{gen}-{i}") != p for i, p in enumerate(parts)):
                raise RuntimeError("not kept")
            k.set_password(SERVICE, "keys", f"{gen}:{len(parts)}")
        except Exception as e:
            raise Unavailable(f"Your computer's key store did not save the keys ({type(e).__name__}). Nothing was changed.") from None
        _MEM.update(loaded=True, data=json.loads(text), parts=len(parts), error=None)
        _remove(k, old)


def _remove(k, head):
    try:
        gen, n = head.split(":")
        names = [f"keys-{gen}-{i}" for i in range(int(n))]
    except (AttributeError, ValueError):
        return
    for name in names:
        try:
            k.delete_password(SERVICE, name)
        except Exception:
            pass


def clear():
    """Delete everything, also when it could not be read."""
    k = _ring()
    with _LOCK:
        try:
            head = k.get_password(SERVICE, "keys")
            _remove(k, head)
            if head is not None:
                k.delete_password(SERVICE, "keys")
        except Exception as e:
            raise Unavailable(f"Your computer's key store did not delete the keys ({type(e).__name__}).") from None
        _MEM.update(loaded=True, data={}, parts=0, error=None)
