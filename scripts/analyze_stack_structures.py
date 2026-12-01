"""Use the retained authenticated reference inputs with the standard analyzer."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.parity_environment import configure,PRIOR_BUILD
configure()
sys.path.insert(0,str(PRIOR_BUILD/'structure-analysis/python'))
from scripts.analyze_gfp_structure import main
if __name__=='__main__':main()
