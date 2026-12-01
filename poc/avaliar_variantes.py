"""Testa leitura + regras em cada variação de aparência (gerada por poc.gerar_variantes).

Uso: python -m poc.avaliar_variantes [--limite N] [--so variação ...]
Mostra, por variação: % de campos lidos certos, erros encontrados, falsos alarmes e tempo.
Grava documents/certidao_obito_erros/variantes/resultado_variantes_<método>.json
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from poc.documentos import TIPOS
from poc.leitor import carregar_modelo, ler_documento
from poc.regras import resumo

MODELO = Path("documents/certidao_obito_erros")
PASTA = MODELO / "variantes"


def _palavras(texto: str | None) -> str:
    return " ".join(re.findall(r"\w+", (texto or "").lower()))


def avaliar(pasta: Path, modelo, limite: int, metodo: str, tipo) -> dict:
    docs = json.loads((pasta / "dataset.json").read_text(encoding="utf-8"))["documents"][: limite or None]
    conta, falhas_campo = Counter(), defaultdict(list)
    detalhes = []
    inicio = time.time()
    for doc in docs:
        gt = {f["field_id"]: f["value"] for f in json.loads((pasta / doc["ground_truth"]).read_text(encoding="utf-8"))["fields"]}
        lido = ler_documento(pasta / doc["pdf"], modelo, metodo)
        for fid, info in lido.items():
            conta["campos"] += 1
            if _palavras(info["texto"]) == _palavras(gt.get(fid)):
                conta["campos_ok"] += 1
            else:
                falhas_campo[fid].append({"doc": doc["pdf"], "lido": info["texto"], "real": gt.get(fid)})
        res = resumo(tipo.verificar({k: v["texto"] for k, v in lido.items()}))
        real = doc.get("error")
        if real:
            regra, campo = tipo.esperado[real]
            conta["com_erro"] += 1
            conta["erro_achado"] += not res["valido"]
            conta["motivo_certo"] += any(e["regra"] == regra and campo in e["campos"] for e in res["erros"])
        else:
            conta["validos"] += 1
            conta["falso_alarme"] += not res["valido"]
        detalhes.append({"doc": doc["pdf"], "erro_real": real, "valido_previsto": res["valido"],
                         "erros": [e["mensagem"] for e in res["erros"]]})
    conta["segundos_por_doc"] = round((time.time() - inicio) / max(1, len(docs)), 1)
    return {"conta": dict(conta), "falhas_campo": falhas_campo, "detalhes": detalhes}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limite", type=int, default=0)
    parser.add_argument("--so", nargs="*")
    parser.add_argument("--metodo", default="auto", choices=("auto", "v1", "v2"))
    parser.add_argument("--pasta", default="variantes", help="subpasta com os lotes, dentro do modelo")
    parser.add_argument("--tipo", default="certidao_obito", choices=sorted(TIPOS))
    args = parser.parse_args()
    tipo = TIPOS[args.tipo]
    modelo = carregar_modelo(tipo.pasta)
    saida = {}
    raiz = tipo.pasta / args.pasta
    for pasta in sorted(p for p in raiz.iterdir() if (p / "dataset.json").is_file()):
        if args.so and pasta.name not in args.so:
            continue
        r = avaliar(pasta, modelo, args.limite, args.metodo, tipo)
        saida[pasta.name] = r
        c = r["conta"]
        piores = sorted(r["falhas_campo"].items(), key=lambda kv: -len(kv[1]))[:4]
        print(f"{pasta.name:26} campos {100 * c['campos_ok'] / c['campos']:5.1f}%  "
              f"erros achados {c.get('erro_achado', 0)}/{c.get('com_erro', 0)} (motivo certo {c.get('motivo_certo', 0)})  "
              f"falsos alarmes {c.get('falso_alarme', 0)}/{c.get('validos', 0)}  {c['segundos_por_doc']} s/doc", flush=True)
        for fid, lista in piores:
            ex = lista[0]
            print(f"      {fid:22} {len(lista)} falhas  ex: lido={ex['lido']!r} real={ex['real']!r}", flush=True)
    (raiz / f"resultado_variantes_{args.metodo}.json").write_text(json.dumps(saida, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
