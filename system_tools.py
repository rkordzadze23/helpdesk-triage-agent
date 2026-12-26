"""
system_tools.py - three READ-ONLY diagnostic tools that look at the computer
the program is running on.

  * get_system_status   : CPU load, RAM, free disk space, uptime
  * list_top_processes  : which programs use the most memory or CPU
  * check_network       : internet / DNS / website reachability test

Design rules (safety):
  * Nothing here changes the system. No tool runs shell commands or kills processes.
  * Every tool returns a dict with a "status" key ("ok", "no_results" or "error")
    and never raises, so a broken tool can never crash the agent.
  * Like in tools.py, this file does NOT decide WHEN a tool is used.
    The LLM decides that; this code only validates arguments and measures.
"""

import json
import os
import platform
import re
import socket
import threading
import time
from typing import Any

try:
    import psutil
except ImportError:  # handled gracefully: the tools return an error dict instead
    psutil = None

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
DEFAULT_PROCESS_LIMIT = 5
HARD_MAX_PROCESSES = 10
PROCESS_SORT_OPTIONS = ("memory", "cpu")
DEFAULT_HOSTNAME = "example.com"

PUBLIC_IP_CHECKS = [("1.1.1.1", 443), ("8.8.8.8", 443)]  # tests internet WITHOUT using DNS
DNS_TIMEOUT = 4.0   # seconds
TCP_TIMEOUT = 3.0   # seconds

# Pseudo-processes that would only confuse the user.
IGNORED_PROCESS_NAMES = {"System Idle Process", "Idle"}

_HOSTNAME_RE = re.compile(r"^[A-Za-z0-9]([A-Za-z0-9.-]{0,251}[A-Za-z0-9])?$")


def psutil_available() -> bool:
    """True if the psutil library is installed (needed by two of the tools)."""
    return psutil is not None


def _missing_psutil() -> dict[str, Any]:
    return {"status": "error",
            "message": "The 'psutil' library is not installed, so this measurement is not "
                       "possible. Install it with: pip install -r requirements.txt"}


def _short_error(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:120]


def _system_drive() -> str:
    """Root of the system drive: 'C:\\' on Windows, '/' elsewhere."""
    if os.name == "nt":
        return os.environ.get("SystemDrive", "C:") + "\\"
    return "/"


# ---------------------------------------------------------------------------
# Argument validation (one function per tool; each returns (clean_args, error))
# ---------------------------------------------------------------------------
def _arguments_to_dict(arguments: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Accept a dict, a JSON string, or nothing at all."""
    if arguments is None or arguments == "":
        return {}, None
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return None, "Arguments are not valid JSON."
    if not isinstance(arguments, dict):
        return None, "Arguments must be a JSON object."
    return arguments, None


def validate_status_arguments(arguments: Any) -> tuple[dict[str, Any] | None, str | None]:
    """get_system_status takes no parameters; extra fields sent by the model are ignored."""
    args, error = _arguments_to_dict(arguments)
    if error:
        return None, error
    return {}, None


def validate_process_arguments(arguments: Any) -> tuple[dict[str, Any] | None, str | None]:
    args, error = _arguments_to_dict(arguments)
    if error:
        return None, error

    sort_by = args.get("sort_by", "memory")
    if not isinstance(sort_by, str) or sort_by.strip().lower() not in PROCESS_SORT_OPTIONS:
        return None, f"'sort_by' must be one of: {', '.join(PROCESS_SORT_OPTIONS)}."
    sort_by = sort_by.strip().lower()

    limit = args.get("limit", DEFAULT_PROCESS_LIMIT)
    if isinstance(limit, str) and limit.isdigit():
        limit = int(limit)
    if isinstance(limit, bool) or not isinstance(limit, int):
        return None, f"'limit' must be an integer between 1 and {HARD_MAX_PROCESSES}."
    limit = max(1, min(limit, HARD_MAX_PROCESSES))

    return {"sort_by": sort_by, "limit": limit}, None


def validate_network_arguments(arguments: Any) -> tuple[dict[str, Any] | None, str | None]:
    args, error = _arguments_to_dict(arguments)
    if error:
        return None, error

    hostname = args.get("hostname", DEFAULT_HOSTNAME)
    if not isinstance(hostname, str) or not hostname.strip():
        return None, "'hostname' must be a non-empty string such as 'example.com'."
    hostname = hostname.strip().lower()
    if "://" in hostname or "/" in hostname:
        return None, "'hostname' must be only a host name like 'example.com', not a full URL."
    if not _HOSTNAME_RE.match(hostname) or ".." in hostname:
        return None, "'hostname' contains characters that are not allowed in a host name."
    return {"hostname": hostname}, None


# ---------------------------------------------------------------------------
# Tool 1: get_system_status
# ---------------------------------------------------------------------------
def get_system_status() -> dict[str, Any]:
    """
    Name:        get_system_status
    Description: Measures the current state of THIS computer (read-only): CPU load,
                 RAM usage, free space on the system drive and uptime since the
                 last boot. Takes about half a second.
    Parameters:  none
    Returns:     {"status": "ok", "summary": str, "cpu_percent": float,
                  "cpu_logical_cores": int, "ram_total_gb": float,
                  "ram_available_gb": float, "ram_used_percent": float,
                  "disk_drive": str, "disk_total_gb": float, "disk_free_gb": float,
                  "disk_used_percent": float, "uptime_hours": float, "os": str}
                 or {"status": "error", "message": str} if measuring failed.
    """
    if psutil is None:
        return _missing_psutil()
    try:
        cpu = psutil.cpu_percent(interval=0.5)
        ram = psutil.virtual_memory()
        drive = _system_drive()
        disk = psutil.disk_usage(drive)
        uptime_hours = round((time.time() - psutil.boot_time()) / 3600, 1)
        cores = psutil.cpu_count(logical=True)
    except Exception as exc:  # psutil can raise OSError / PermissionError
        return {"status": "error", "message": f"Could not read system status: {_short_error(exc)}"}

    gb = 1024 ** 3
    result = {
        "status": "ok",
        "cpu_percent": round(cpu, 1),
        "cpu_logical_cores": cores,
        "ram_total_gb": round(ram.total / gb, 1),
        "ram_available_gb": round(ram.available / gb, 1),
        "ram_used_percent": round(ram.percent, 1),
        "disk_drive": drive,
        "disk_total_gb": round(disk.total / gb, 1),
        "disk_free_gb": round(disk.free / gb, 1),
        "disk_used_percent": round(disk.percent, 1),
        "uptime_hours": uptime_hours,
        "os": platform.platform(),
    }
    result["summary"] = (f"CPU {result['cpu_percent']}%, RAM {result['ram_used_percent']}% used, "
                         f"disk {drive} {result['disk_used_percent']}% used, "
                         f"uptime {uptime_hours} h")
    return result


# ---------------------------------------------------------------------------
# Tool 2: list_top_processes
# ---------------------------------------------------------------------------
def list_top_processes(sort_by: str = "memory", limit: int = DEFAULT_PROCESS_LIMIT) -> dict[str, Any]:
    """
    Name:        list_top_processes
    Description: Lists the programs that currently use the most memory or CPU on
                 THIS computer (read-only). Processes with the same name (for
                 example many 'chrome.exe') are added together. Takes about
                 half a second.
    Parameters:  sort_by (str, optional): "memory" (default) or "cpu"
                 limit   (int, optional): how many programs to return, 1-10 (default 5)
    Returns:     {"status": "ok", "sort_by": str, "summary": str,
                  "processes": [{"name": str, "instances": int,
                                 "memory_mb": int, "cpu_percent": float}, ...]}
                 {"status": "no_results", "message": str} if no process could be read
                 {"status": "error", "message": str} if measuring failed.
                 cpu_percent is the share of the TOTAL CPU capacity (all cores).
    """
    if psutil is None:
        return _missing_psutil()
    try:
        procs = list(psutil.process_iter(["name"]))
        for p in procs:                      # first call only starts the measurement
            try:
                p.cpu_percent(None)
            except (psutil.Error, OSError):
                pass
        time.sleep(0.5)

        cores = psutil.cpu_count(logical=True) or 1
        groups: dict[str, dict[str, Any]] = {}
        for p in procs:
            try:
                name = p.info.get("name") or "unknown"
                if name in IGNORED_PROCESS_NAMES:
                    continue
                memory = p.memory_info().rss
                cpu = p.cpu_percent(None) / cores
            except (psutil.Error, OSError):  # process ended or access denied: skip it
                continue
            g = groups.setdefault(name, {"name": name, "instances": 0,
                                         "memory_bytes": 0, "cpu_percent": 0.0})
            g["instances"] += 1
            g["memory_bytes"] += memory
            g["cpu_percent"] += cpu
    except Exception as exc:
        return {"status": "error", "message": f"Could not read the process list: {_short_error(exc)}"}

    if not groups:
        return {"status": "no_results", "message": "No readable processes were found."}

    key = "memory_bytes" if sort_by == "memory" else "cpu_percent"
    top = sorted(groups.values(), key=lambda g: g[key], reverse=True)[:limit]
    processes = [{"name": g["name"], "instances": g["instances"],
                  "memory_mb": round(g["memory_bytes"] / 1024 ** 2),
                  "cpu_percent": round(g["cpu_percent"], 1)} for g in top]
    summary = ", ".join(f"{p['name']} ({p['memory_mb']} MB, {p['cpu_percent']}% CPU)" for p in processes)
    return {"status": "ok", "sort_by": sort_by, "processes": processes,
            "summary": f"Top by {sort_by}: {summary}"}


# ---------------------------------------------------------------------------
# Tool 3: check_network
# ---------------------------------------------------------------------------
def _with_timeout(func, seconds: float):
    """Run func() in a helper thread; raise TimeoutError if it takes longer than `seconds`.
    (socket.getaddrinfo has no timeout option of its own.)"""
    box: dict[str, Any] = {}

    def runner() -> None:
        try:
            box["value"] = func()
        except BaseException as exc:  # noqa: BLE001 - passed on to the caller
            box["error"] = exc

    thread = threading.Thread(target=runner, daemon=True)
    thread.start()
    thread.join(seconds)
    if thread.is_alive():
        raise TimeoutError(f"no answer after {seconds} seconds")
    if "error" in box:
        raise box["error"]
    return box["value"]


def _tcp_connect(host: str, port: int) -> None:
    with socket.create_connection((host, port), timeout=TCP_TIMEOUT):
        pass


def check_network(hostname: str = DEFAULT_HOSTNAME) -> dict[str, Any]:
    """
    Name:        check_network
    Description: Tests the network connection of THIS computer in three separate
                 steps, so the user can see WHERE it breaks:
                   1. TCP connection to a public IP address (1.1.1.1, then 8.8.8.8)
                      - works without DNS, so it shows if the internet is reachable at all
                   2. DNS lookup of the host name
                   3. TCP connection to the host name on port 443 (only if step 2 worked)
                 No data is sent; it only opens and closes connections.
                 In the worst case (network down) it takes about 13 seconds.
    Parameters:  hostname (str, optional): host name to test, e.g. "example.com"
                 (default). A host name only, not a URL.
    Returns:     {"status": "ok", "hostname": str, "summary": str,
                  "internet_by_ip": {"reachable": bool, "tested": str|None, "error": str|None},
                  "dns": {"ok": bool, "addresses": [str], "error": str|None},
                  "website": {"reachable": bool|None, "error": str|None}}
                 or {"status": "error", "message": str} for invalid arguments or an
                 unexpected failure.
                 A broken network is NOT an error: the tool worked and the failed
                 steps are reported as findings (reachable = false).
    """
    # Step 1: public IP, no DNS involved
    ip_result: dict[str, Any] = {"reachable": False, "tested": None, "error": None}
    for ip, port in PUBLIC_IP_CHECKS:
        try:
            _tcp_connect(ip, port)
            ip_result.update(reachable=True, tested=f"{ip}:{port}", error=None)
            break
        except OSError as exc:  # includes timeouts and "network unreachable"
            ip_result["error"] = _short_error(exc)

    # Step 2: DNS
    dns_result: dict[str, Any] = {"ok": False, "addresses": [], "error": None}
    try:
        infos = _with_timeout(lambda: socket.getaddrinfo(hostname, 443, proto=socket.IPPROTO_TCP),
                              DNS_TIMEOUT)
        addresses = sorted({info[4][0] for info in infos}, key=lambda a: (":" in a, a))
        if addresses:
            dns_result.update(ok=True, addresses=addresses[:3])
        else:
            dns_result["error"] = "The lookup returned no addresses."
    except (OSError, TimeoutError) as exc:  # socket.gaierror is an OSError
        dns_result["error"] = _short_error(exc)

    # Step 3: the host itself (only possible if DNS worked)
    site_result: dict[str, Any] = {"reachable": None, "error": None}
    if dns_result["ok"]:
        try:
            _tcp_connect(dns_result["addresses"][0], 443)
            site_result["reachable"] = True
        except OSError as exc:
            site_result.update(reachable=False, error=_short_error(exc))

    parts = [
        "Connection to a public IP address: "
        + (f"succeeded ({ip_result['tested']})" if ip_result["reachable"] else "failed"),
        f"DNS lookup for {hostname}: " + ("succeeded" if dns_result["ok"] else "failed"),
    ]
    if site_result["reachable"] is not None:
        parts.append(f"Connection to {hostname}:443: "
                     + ("succeeded" if site_result["reachable"] else "failed"))
    else:
        parts.append(f"Connection to {hostname}:443: not tested (DNS failed)")

    return {"status": "ok", "hostname": hostname, "summary": "; ".join(parts) + ".",
            "internet_by_ip": ip_result, "dns": dns_result, "website": site_result}
