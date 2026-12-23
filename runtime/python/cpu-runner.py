"""Execute a CPU reference experiment in Pyodide, without the CUDA toolchain."""
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
import traceback


class CPUConsole(StringIO):
    truncated = False

    def write(self, text):
        remaining = max(0, 16384 - self.tell())
        self.truncated |= len(text) > remaining
        super().write(text[:remaining])
        return len(text)

    def result(self):
        return self.getvalue() + ("\n[Output truncated.]\n" if self.truncated else "")


def run_cpu_program(source, filename):
    console = CPUConsole()
    try:
        with redirect_stdout(console), redirect_stderr(console):
            exec(compile(source, filename, "exec"), {"__name__": "__main__"})
        return json.dumps({"stdout": console.result()})
    except Exception:
        return json.dumps({"stdout": console.result(), "error": traceback.format_exc(limit=8)[-4500:]})
