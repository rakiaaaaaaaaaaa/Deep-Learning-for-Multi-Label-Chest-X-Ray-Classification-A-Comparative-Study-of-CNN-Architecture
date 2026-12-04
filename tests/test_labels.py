import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chestxray14.config import LABELS
from chestxray14.data import encode_labels

def test_no_finding_is_all_zero():
    assert encode_labels("No Finding") == [0.0] * len(LABELS)

def test_multiple_findings_are_multi_hot():
    encoded = encode_labels("Atelectasis|Effusion")
    assert encoded[LABELS.index("Atelectasis")] == 1.0
    assert encoded[LABELS.index("Effusion")] == 1.0
    assert sum(encoded) == 2.0
