"""Checks for anything that arrives from the browser before it is used in a file name."""
import re
from urllib.parse import urlparse

# RELIANCE, M&M, BAJAJ-AUTO, 360ONE, NIFTY, ^CNXAUTO, NIFTY_FIN_SERVICE.NS ... and nothing that can point to another folder
_SYMBOL = re.compile(r"\^?[A-Z0-9][A-Z0-9&_-]{0,39}(\.[A-Z]{1,3})?")
LOCAL_HOSTS = ("localhost", "127.0.0.1")


def symbol(text):
    """The symbol in capitals, or ValueError when it is not shaped like one."""
    s = str(text).strip().upper()
    if not _SYMBOL.fullmatch(s):
        raise ValueError("That is not a stock or index symbol.")
    return s


def symbol_file(folder, sym, ext):
    """The file of one symbol, always directly inside `folder`."""
    p = folder / f"{symbol(sym)}{ext}"
    if p.resolve().parent != folder.resolve():
        raise ValueError("That file is outside the data folder.")
    return p


def link(url, other="https://news.google.com/"):
    """A web address from a feed, only when it really is one (never javascript: or a file)."""
    u = str(url or "").strip()
    return u if re.match(r"https?://[^\s]+$", u, re.I) else other


def local_request(headers, path):
    """True for requests from this computer's own pages. Other websites can point their address at this
    computer (the Host is then theirs) or call the app's data addresses from their page (Sec-Fetch-Site)."""
    if (headers.get("Host") or "").split(":")[0].lower() not in LOCAL_HOSTS:
        return False
    return not urlparse(path).path.startswith("/api/") or headers.get("Sec-Fetch-Site") in (None, "same-origin", "none")
