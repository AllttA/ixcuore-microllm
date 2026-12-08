"""Runs platforms/psp/EBOOT.PBP in the PPSSPP emulator (Windows build) and prints RESULTS.TXT.

    python tools/run_ppsspp.py --ppsspp C:/ppsspp/PPSSPPWindows64.exe [--model MODEL.BIN] [--prompt "text"]

The app is copied to <memstick>/PSP/GAME/MICROLLM/ (memstick: --memstick, default the "memstick"
folder next to the emulator, as in a portable PPSSPP install), the emulator is started, and the
script waits until RESULTS.TXT ends with "done", then closes the emulator.
Emulator timings are NOT PSP timings: PPSSPP runs the code on the PC's CPU. Use this run to check that
the build works and that last= matches the desktop; measure speed on a real PSP.
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

root = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppsspp", required=True, type=Path, help="PPSSPPWindows64.exe (or PPSSPPSDL on Linux)")
    ap.add_argument("--memstick", type=Path, help="emulator memory stick folder")
    ap.add_argument("--eboot", type=Path, default=root / "platforms/psp/EBOOT.PBP")
    ap.add_argument("--model", type=Path, help="copied as MODEL.BIN")
    ap.add_argument("--prompt", help="written to PROMPT.TXT")
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--out", type=Path, help="copy RESULTS.TXT here")
    a = ap.parse_args()
    stick = a.memstick or a.ppsspp.parent / "memstick"
    game = stick / "PSP/GAME/MICROLLM"
    game.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(a.eboot, game / "EBOOT.PBP")
    for name in ("MODEL.BIN", "PROMPT.TXT", "RESULTS.TXT"):
        (game / name).unlink(missing_ok=True)
    if a.model:
        shutil.copyfile(a.model, game / "MODEL.BIN")
    if a.prompt is not None:
        (game / "PROMPT.TXT").write_text(a.prompt, encoding="utf-8")
    results = game / "RESULTS.TXT"
    with tempfile.TemporaryDirectory() as tmp:
        ini = Path(tmp) / "microllm.ini"
        ini.write_text("[General]\nPauseOnLostFocus = False\n")
        proc = subprocess.Popen([str(a.ppsspp), str(game / "EBOOT.PBP"), "--config=" + str(ini)], cwd=a.ppsspp.parent)
        try:
            deadline = time.monotonic() + a.timeout
            while time.monotonic() < deadline:
                if results.exists() and results.read_bytes().endswith(b"done\n"):
                    break
                if proc.poll() is not None:
                    sys.exit("emulator exited before the app finished")
                time.sleep(0.5)
            else:
                sys.exit("timed out; partial results:\n" + (results.read_text(encoding="utf-8", errors="replace") if results.exists() else ""))
        finally:
            proc.kill()
    text = results.read_text(encoding="utf-8", errors="replace")
    print(text, end="")
    if a.out:
        a.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
