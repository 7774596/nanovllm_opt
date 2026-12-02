import faulthandler
from pathlib import Path
import sys

faulthandler.enable()
faulthandler.dump_traceback_later(55)
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "benchmarks"))
from run_phase2a_ablation import main
from run_phase2b_ablation import STAGES

if __name__ == "__main__":
    main(STAGES, phase2b=True)
