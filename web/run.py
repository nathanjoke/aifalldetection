"""One command: python run.py  -> backend :8000 + frontend :5173"""
import os, shutil, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
FE = os.path.join(HERE, "frontend")
npm = shutil.which("npm") or shutil.which("npm.cmd")
if not npm:
    sys.exit("npm not found - install Node.js 18+ first (or run only the backend)")
if not os.path.isdir(os.path.join(FE, "node_modules")):
    subprocess.check_call([npm, "install"], cwd=FE)
procs = [subprocess.Popen([sys.executable, os.path.join(HERE, "backend", "main.py")]),
         subprocess.Popen([npm, "run", "dev"], cwd=FE)]
print("\n  Backend  http://localhost:8000\n  Web      http://localhost:5173   (Ctrl+C to stop)\n")
try:
    procs[0].wait()
except KeyboardInterrupt:
    pass
finally:
    for p in procs:
        p.terminate()
