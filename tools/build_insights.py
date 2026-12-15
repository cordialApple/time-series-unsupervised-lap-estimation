import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lap_estimation.insights_report import write_insights


def main():
    for path in write_insights(ROOT):
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
