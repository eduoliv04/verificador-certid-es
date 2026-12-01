"""Cria gabarito.csv (abre no Excel/Numbers) a partir do dataset.json de um lote.

Uso: python scripts/poc_gabarito.py <pasta do lote>   (sem pasta: usa o lote mais recente)
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path("documents/certidao_obito_erros/dataset")


def main() -> None:
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else max((p for p in ROOT.iterdir() if p.is_dir()), key=lambda p: p.name)
    manifest = json.loads((folder / "dataset.json").read_text(encoding="utf-8"))
    rows = []
    for doc in manifest["documents"]:
        truth = json.loads((folder / doc["ground_truth"]).read_text(encoding="utf-8")).get("validation_truth", {})
        errors = truth.get("errors") or []
        if not errors:
            rows.append([doc["pdf"], "VÁLIDO", "", "", "", ""])
            continue
        error = errors[0]
        printed = {f["field_id"]: f["value"] for f in json.loads((folder / doc["ground_truth"]).read_text(encoding="utf-8"))["fields"]}
        changed = error["changed_fields"]
        rows.append([doc["pdf"], "COM ERRO", error["description"], ", ".join(changed),
                     " | ".join(f"{c}={printed.get(c) or '(vazio)'}" for c in changed),
                     " | ".join(f"{c}={error['original_values'].get(c, '')}" for c in changed)])
    out = folder / "gabarito.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle, delimiter=";")
        writer.writerow(["documento", "situacao", "erro", "campos", "valor impresso (errado)", "valor correto"])
        writer.writerows(rows)
    total = len(rows)
    wrong = sum(1 for row in rows if row[1] == "COM ERRO")
    print(f"{out}\n{total} documentos: {total - wrong} válidos, {wrong} com erro")


if __name__ == "__main__":
    main()
