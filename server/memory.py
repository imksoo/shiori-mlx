import ctypes
import os
import psutil

G=1<<30


def level(used,available):
    if used>=96*G or available<12*G:
        raise MemoryError("generation memory limit")
    return used<84*G and available>=24*G


class Guard:
    def __init__(self):
        self.proc=psutil.Process()
        self.read=ctypes.CDLL('/usr/lib/libproc.dylib').proc_pid_rusage
        self.buf=(ctypes.c_uint64*256)()
        self.peak=0

    def __call__(self):
        if self.read(os.getpid(),4,ctypes.byref(self.buf))!=0 or not self.buf[9]:
            raise MemoryError("memory telemetry unavailable")
        used=max(self.proc.memory_info().rss,self.buf[9])
        self.peak=max(self.peak,used)
        return level(used,psutil.virtual_memory().available)
