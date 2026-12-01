"""Mede a qualidade da leitura (OCR): compara o texto lido com o valor impresso no gabarito.

Uso: python -m poc.avaliar_leitura [--limite N] [pasta do lote]
Grava leitura.json (o que foi lido em cada documento) e mostra o acerto por campo.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

from poc.leitor import carregar_modelo, ler_documento

MODELO = Path("documents/certidao_obito_erros")


def _norm(texto: str | None) -> str:
    return re.sub(r"\s+", " ", (texto or "")).strip()


def _palavras(texto: str | None) -> str:
    return " ".join(re.findall(r"\w+", (texto or "").lower()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("pasta", nargs="?")
    parser.add_argument("--limite", type=int, default=0)
    args = parser.parse_args()
    pasta = Path(args.pasta) if args.pasta else max((p for p in (MODELO / "dataset").iterdir() if p.is_dir()), key=lambda p: p.name)
    modelo = carregar_modelo(MODELO)
    manifest = json.loads((pasta / "dataset.json").read_text(encoding="utf-8"))
    docs = manifest["documents"][: args.limite or None]
    acertos, total, erros = defaultdict(int), defaultdict(int), defaultdict(list)
    acertos_palavras = defaultdict(int)
    leitura = {}
    inicio = time.time()
    for n, doc in enumerate(docs, 1):
        gabarito = {f["field_id"]: f["value"] for f in json.loads((pasta / doc["ground_truth"]).read_text(encoding="utf-8"))["fields"]}
        lido = ler_documento(pasta / doc["pdf"], modelo)
        leitura[doc["pdf"]] = lido
        for fid, info in lido.items():
            real = _norm(gabarito.get(fid))
            total[fid] += 1
            acertos_palavras[fid] += _palavras(info["texto"]) == _palavras(real)
            if _norm(info["texto"]) == real:
                acertos[fid] += 1
            else:
                erros[fid].append((doc["pdf"], info["texto"], real))
        print(f"\r{n}/{len(docs)} documentos lidos", end="", flush=True)
    segundos = time.time() - inicio
    (pasta / "leitura.json").write_text(json.dumps(leitura, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"\nTempo médio: {segundos / len(docs):.1f} s por documento\n")
    soma_a, soma_t = sum(acertos.values()), sum(total.values())
    soma_p = sum(acertos_palavras.values())
    print(f"Acerto geral (texto idêntico):       {soma_a}/{soma_t} campos ({100 * soma_a / soma_t:.1f}%)")
    print(f"Acerto geral (ignorando pontuação):  {soma_p}/{soma_t} campos ({100 * soma_p / soma_t:.1f}%)\n")
    print(f"{'campo':24} {'idêntico':>9} {'s/ pont.':>9}")
    for fid in sorted(total, key=lambda f: acertos[f] / total[f]):
        taxa = 100 * acertos[fid] / total[fid]
        if taxa < 100:
            exemplos = "; ".join(f"lido={lido!r} real={real!r}" for _, lido, real in erros[fid][:2])
            print(f"{fid:24} {taxa:8.1f}% {100 * acertos_palavras[fid] / total[fid]:8.1f}%   ex: {exemplos[:220]}")
    print("(campos não listados: 100% de acerto)")


if __name__ == "__main__":
    main()
