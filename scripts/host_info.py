"""Optional metadata for CPU benchmarks. Missing counters do not invalidate a run."""

import platform
import subprocess
from pathlib import Path


def sysctl(key):
    try:
        return subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", key], text=True, stderr=subprocess.DEVNULL, timeout=3
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def proc_field(path, key):
    try:
        for line in Path(path).read_text().splitlines():
            field, _, value = line.partition(":")
            if field.strip() == key:
                return value.strip()
    except OSError:
        pass
    return ""


def host_info():
    cpu = ""
    ram = None
    if platform.system() == "Darwin":
        cpu = sysctl("machdep.cpu.brand_string")
        size = sysctl("hw.memsize")
        if size.isdecimal():
            ram = int(size) // 1024
    elif platform.system() == "Linux":
        cpu = proc_field("/proc/cpuinfo", "model name")
        size = proc_field("/proc/meminfo", "MemTotal").partition(" ")[0]
        if size.isdecimal():
            ram = int(size)
    return {"cpu": cpu or platform.machine() or None, "host_ram_kib": ram}
