
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))

from kreda.rl.policy_evaluation import main

if __name__ == '__main__':
    main(PROJECT)
