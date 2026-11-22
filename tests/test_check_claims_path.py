"""scripts/check_claims.get_path：点分路径，列表用整数下标。"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from check_claims import get_path  # noqa: E402


def test_get_path_list_index():
    o = {"a": {"b": [0.1, {"c": 2}]}}
    assert get_path(o, "a.b.0") == 0.1 and get_path(o, "a.b.1.c") == 2


if __name__ == "__main__":
    test_get_path_list_index()
    print("PASS test_get_path_list_index")
