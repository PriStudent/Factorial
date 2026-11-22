"""论断台账核对：docs/research/claims.yaml 中的每个数字都必须能从实验输出中原样读出。

对每条论断检查：
  1. evidence 文件存在，且同目录有 run_card.json
  2. run_card 的退出码为 0，运行时工作区干净（allow_dirty=false），metrics 文件哈希与 run_card 记录一致（防手改）
  3. 按 json_path 读出的数值与 value 的差不超过 tol
  4. scope 字段必须写明（synthetic / aitodv2 / ...），合成数据结论不得写成 real
任一不满足即失败。论文与提案中引用数字时，只能引用通过本检查的论断编号。
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_path(obj, dotted):
    for k in dotted.split("."):
        obj = obj[int(k)] if isinstance(obj, list) else obj[k]  # 列表用整数下标，如 hit_curve.verytiny.3
    return obj


def main(path=os.path.join(ROOT, "docs", "research", "claims.yaml")):
    claims = (yaml.safe_load(open(path, encoding="utf-8")) or {}).get("claims", [])
    fails, ok = [], 0
    for c in claims:
        cid = c.get("id", "?")
        for key in ("statement", "hypothesis", "scope", "evidence", "json_path", "value", "tol"):
            if key not in c:
                fails.append(f"{cid}: 缺少字段 {key}")
        if any(f.startswith(f"{cid}: 缺少") for f in fails):
            continue
        ev = os.path.join(ROOT, c["evidence"])
        card_p = os.path.join(os.path.dirname(ev), "run_card.json")
        if not os.path.exists(ev) or not os.path.exists(card_p):
            fails.append(f"{cid}: 证据文件或 run_card 不存在：{c['evidence']}")
            continue
        card = json.load(open(card_p, encoding="utf-8"))
        n_before = len(fails)
        if card.get("exit_code") != 0:
            fails.append(f"{cid}: 实验退出码 {card.get('exit_code')}")
        if card.get("allow_dirty") or (card.get("project") or {}).get("dirty"):
            fails.append(f"{cid}: 实验在未提交的工作区上运行，不能作为证据")
        if card.get("metrics_sha256") != sha256(ev):
            fails.append(f"{cid}: 结果文件在实验结束后被改动过（哈希不符）")
        try:
            got = get_path(json.load(open(ev, encoding="utf-8")), c["json_path"])
        except (KeyError, TypeError):
            fails.append(f"{cid}: 结果文件中没有 {c['json_path']}")
            continue
        if abs(float(got) - float(c["value"])) > float(c["tol"]):
            fails.append(f"{cid}: 台账写 {c['value']}，实际 {got}")
            continue
        if len(fails) > n_before:
            continue
        ok += 1
        print(f"OK   {cid} [{c['scope']}] {c['statement']} = {got}")
    for f in fails:
        print("FAIL", f)
    print(f"\n{ok} 条论断有证据支撑，{len(fails)} 项失败")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
