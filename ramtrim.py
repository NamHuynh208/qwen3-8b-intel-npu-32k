r"""Dọn RAM khi chạy model lớn: lúc RAM trống thấp, ép các tiến trình KHÁC trả working set (EmptyWorkingSet),
rồi xoá standby cache (cache file của Windows; cần quyền admin, không có thì bỏ qua).
Dữ liệu bị đẩy ra standby/pagefile; app đó dùng lại sẽ nạp lại (chậm chút). Không đụng server.py và chính nó.
Tự thoát khi không còn server.py chạy (để bat mở bằng admin không treo mãi).
Dùng: .venv\Scripts\python ramtrim.py [ngưỡng_GB=4] [chu_kỳ_s=15]     |  --once: dọn 1 lần, in số GB lấy lại được.
"""
import ctypes
import sys
import time

import psutil

sys.stdout.reconfigure(encoding="utf-8")
args = [a for a in sys.argv[1:] if not a.startswith("--")]
# --keep=a.py,b.py: giữ thêm các script khác ngoài server.py (vd script đo model đang chạy)
KEEP = ("server.py", *[k for a in sys.argv if a.startswith("--keep=") for k in a[7:].split(",") if k])
LOW_GB = float(args[0]) if args else 4.0
INTERVAL = float(args[1]) if len(args) > 1 else 15.0
COOLDOWN = 60  # dọn liên tục làm app khác nạp lại liên tục → chậm cả máy
ACCESS = 0x1000 | 0x0100  # PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_SET_QUOTA
SKIP_NAMES = {"System", "Registry", "Memory Compression", "Idle", "smss.exe", "csrss.exe", "wininit.exe"}
k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
k32.OpenProcess.restype = ctypes.c_void_p
adv = ctypes.WinDLL("advapi32", use_last_error=True)


class LUID(ctypes.Structure):
    _fields_ = [("Low", ctypes.c_uint32), ("High", ctypes.c_int32)]


class TOKEN_PRIVILEGES(ctypes.Structure):
    _fields_ = [("Count", ctypes.c_uint32), ("Luid", LUID), ("Attr", ctypes.c_uint32)]


def enable_privilege(name):
    tok = ctypes.c_void_p()
    if not adv.OpenProcessToken(ctypes.c_void_p(-1), 0x20 | 0x8, ctypes.byref(tok)):  # ADJUST_PRIVILEGES | QUERY
        return False
    tp = TOKEN_PRIVILEGES(1, LUID(), 2)  # SE_PRIVILEGE_ENABLED
    ok = adv.LookupPrivilegeValueW(None, name, ctypes.byref(tp.Luid)) and \
        adv.AdjustTokenPrivileges(tok, False, ctypes.byref(tp), 0, None, None)
    err = ctypes.get_last_error()  # 1300 = ERROR_NOT_ALL_ASSIGNED: không chạy bằng admin
    k32.CloseHandle(tok)
    return bool(ok) and err == 0


def purge_standby():
    """Xoá standby list (như RAMMap 'Empty Standby List'). Trả False nếu thiếu quyền admin."""
    if not enable_privilege("SeProfileSingleProcessPrivilege"):
        return False
    cmd = ctypes.c_int(4)  # MemoryPurgeStandbyList
    return ctypes.windll.ntdll.NtSetSystemInformation(80, ctypes.byref(cmd), ctypes.sizeof(cmd)) == 0  # SystemMemoryListInformation


def server_running():
    for p in psutil.process_iter(["name"]):
        try:
            if p.info["name"] == "llama-server.exe" or \
                    p.info["name"] == "python.exe" and any(c.endswith("server.py") for c in p.cmdline()):
                return True
        except psutil.Error:
            pass
    return False


def avail_gb():
    return psutil.virtual_memory().available / 2**30


def protected(p):
    """Không dọn: chính nó, server model (đang cần toàn bộ trọng số trong RAM), tiến trình hệ thống."""
    if p.pid in (0, 4, psutil.Process().pid) or p.info["name"] in SKIP_NAMES:
        return True
    try:
        return any(c.endswith(KEEP) for c in p.cmdline())
    except psutil.Error:
        return True


def trim():
    n = 0
    for p in psutil.process_iter(["name"]):
        if protected(p):
            continue
        h = k32.OpenProcess(ACCESS, False, p.pid)
        if h:  # không có quyền (tiến trình admin/hệ thống) thì bỏ qua
            n += bool(psapi.EmptyWorkingSet(ctypes.c_void_p(h)))
            k32.CloseHandle(ctypes.c_void_p(h))
    return n


def run_once():
    before = avail_gb()
    n = trim()
    time.sleep(1)  # Windows cần chút thời gian để chuyển trang sang standby
    purged = purge_standby()
    after = avail_gb()
    print(f"{time.strftime('%H:%M:%S')} dọn {n} tiến trình, standby {'đã xoá' if purged else 'bỏ qua (cần admin)'}: "
          f"RAM trống {before:.1f} → {after:.1f} GB (+{after - before:.1f})", flush=True)


if __name__ == "__main__":
    if "--once" in sys.argv:
        run_once()
        sys.exit()
    me = psutil.Process()
    family = {me.pid, me.ppid(), *(c.pid for c in me.children())}  # python venv chạy qua launcher → 2 tiến trình
    for p in psutil.process_iter(["name"]):
        try:
            if p.pid not in family and p.info["name"] == "python.exe" and any(c.endswith("ramtrim.py") for c in p.cmdline()):
                sys.exit(print("ramtrim đã chạy sẵn, thoát."))  # mở bat nhiều lần không sinh nhiều bản dọn chồng nhau
        except psutil.Error:
            pass
    print(f"ramtrim: dọn khi RAM trống < {LOW_GB} GB, kiểm tra mỗi {INTERVAL:.0f}s", flush=True)
    last = 0.0
    time.sleep(INTERVAL)  # chờ server kịp khởi động
    while server_running():
        if avail_gb() < LOW_GB and time.time() - last > COOLDOWN:
            run_once()
            last = time.time()
        time.sleep(INTERVAL)
