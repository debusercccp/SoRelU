"""Autodetector di GPU per TensorFlow.

Va importato PRIMA di tensorflow. Precarica le librerie CUDA installate da
`tensorflow[and-cuda]` (site-packages/nvidia/*/lib), cosi' TensorFlow le trova
anche senza LD_LIBRARY_PATH (es. lanciando SoReLu/bin/python senza activate).
Se non c'e' una GPU NVIDIA o le librerie mancano non fa nulla: si resta su CPU.
"""

import ctypes
import glob
import os
import shutil
import site
import sys


def _nvidia_lib_dirs():
    dirs = []
    for sp in site.getsitepackages() + [site.getusersitepackages()]:
        dirs += glob.glob(os.path.join(sp, "nvidia", "*", "lib"))
    return sorted(set(dirs))


def _has_nvidia_driver():
    try:
        ctypes.CDLL("libcuda.so.1")
        return True
    except OSError:
        return shutil.which("nvidia-smi") is not None


# Librerie che TensorFlow apre all'avvio per registrare la GPU (piu' le loro
# dipendenze). cuDNN e NCCL non servono: TensorFlow le trova da solo.
_LIBS = ("cudart", "nvJitLink", "cublasLt", "cublas", "cufft", "cusparse", "cusolver")


def _preload(dirs):
    """Carica le librerie CUDA; quelle che dipendono da altre non ancora
    caricate vengono ritentate finche' si fanno progressi."""
    pending = [
        p for d in dirs for name in _LIBS
        for p in glob.glob(os.path.join(d, f"lib{name}.so.*"))
        if os.path.isfile(p)
    ]
    while pending:
        failed = []
        for path in pending:
            try:
                ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                failed.append(path)
        if len(failed) == len(pending):
            break
        pending = failed
    return pending


def setup():
    if "tensorflow" in sys.modules:
        print("[gpu] attenzione: tensorflow e' gia' importato, importa gpu prima", file=sys.stderr)
    if not _has_nvidia_driver():
        return False
    dirs = _nvidia_lib_dirs()
    if not dirs:
        return False
    _preload(dirs)
    return True


def describe():
    """Stampa su quale dispositivo girera' TensorFlow."""
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        names = [tf.config.experimental.get_device_details(g).get("device_name", g.name) for g in gpus]
        print(f"[gpu] TensorFlow usa la GPU: {', '.join(names)}")
    else:
        print("[gpu] nessuna GPU disponibile, TensorFlow usa la CPU")
    return bool(gpus)


setup()
