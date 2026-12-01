"""Mede a leitura por OCR das certidões reais digitalizadas (criadas por poc/digitalizar.py).

Para cada PDF digitalizado compara com a leitura do PDF eletrônico original (o gabarito):
- campos lidos iguais ao texto digital;
- conclusão igual (mesmas regras com erro) e, nas cópias com erro proposital, se o erro foi apontado.
Uso: python -m poc.avaliar_digitalizadas --tipo certidao_casamento [--limite 5]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from poc.documentos import TIPOS
from poc.leitor_digital import ler_certidao_eletronica
from poc.leitor_nacional import ler_certidao_nacional
from poc.regras import rebaixar_incertos, resumo
from poc.testar_reais import EXTRAS

RAIZ = Path(__file__).resolve().parent.parent


def _conclusao(res: dict) -> set:
    return {(e["regra"], tuple(sorted(e["campos"]))) for e in res["erros"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tipo", required=True, choices=sorted(TIPOS))
    ap.add_argument("--origem", choices=["digitalizadas", "fotografadas"], default="digitalizadas")
    ap.add_argument("--limite", type=int, default=0, help="só os N primeiros de cada grupo (0 = todos)")
    args = ap.parse_args()
    tipo = TIPOS[args.tipo]
    esperado = tipo.esperado | EXTRAS.get(args.tipo, {})
    raiz = tipo.pasta / f"reais_{args.origem}"
    gabarito = json.loads((raiz / "gabarito.json").read_text(encoding="utf-8"))
    if args.limite:
        orig = [g for g in gabarito if g["erro"] is None][: args.limite]
        err = [g for g in gabarito if g["erro"]][: args.limite]
        gabarito = orig + err
    erros_dir = tipo.pasta / "reais_com_erros"
    linhas, campos_ok, campos_total, segundos = [], 0, 0, []
    por_campo: dict[str, list[int]] = {}
    for n, g in enumerate(gabarito, 1):
        fonte = Path(g["origem"]) if g["erro"] is None else erros_dir / Path(g["arquivo"]).name
        certo = {k: v["texto"] for k, v in ler_certidao_eletronica(fonte, args.tipo)["valores"].items()}
        inicio = time.time()
        lido = ler_certidao_nacional(raiz / g["arquivo"])
        segundos.append(time.time() - inicio)
        valores = {k: v["texto"] for k, v in lido["valores"].items()}
        iguais = [k for k in certo if valores.get(k, "") == certo[k]]
        for k in certo:
            por_campo.setdefault(k, [0, 0])
            por_campo[k][0] += k in iguais
            por_campo[k][1] += 1
        campos_ok += len(iguais)
        campos_total += len(certo)
        confiancas = {k: v["confianca"] for k, v in lido["valores"].items()}
        r_certo = resumo(tipo.verificar(certo))
        r_lido = resumo(rebaixar_incertos(tipo.verificar(valores), confiancas))
        legivel = lido.get("legivel", True)
        mesma = _conclusao(r_certo) == _conclusao(r_lido)
        achou = None
        if g["erro"]:
            regra, campo = esperado[g["erro"]]
            achou = any(e["regra"] == regra and campo in e["campos"] for e in r_lido["erros"])
        linhas.append({"arquivo": g["arquivo"], "erro": g["erro"], "preset": g.get("preset", g.get("nivel")), "tipo_lido": lido["tipo"],
                       "campos_iguais": len(iguais), "campos": len(certo), "legivel": legivel, "qualidade": lido.get("qualidade"), "mesma_conclusao": mesma,
                       "valido_digital": r_certo["valido"], "valido_ocr": r_lido["valido"], "erro_apontado": achou,
                       "erros_ocr": [e["mensagem"] for e in r_lido["erros"]],
                       "diferencas": {k: [certo[k], valores.get(k, "")] for k in certo if k not in iguais},
                       "segundos": round(segundos[-1], 1)})
        print(f"{n}/{len(gabarito)} {g['arquivo'][:60]}: {len(iguais)}/{len(certo)} campos, "
              f"{'mesma conclusão' if mesma else 'CONCLUSÃO DIFERENTE'}"
              + ("" if achou is None else f", erro {'apontado' if achou else 'NÃO apontado'}"), flush=True)
    (raiz / "resultado_ocr.json").write_text(json.dumps(linhas, ensure_ascii=False, indent=2), encoding="utf-8")
    ilegiveis = [l for l in linhas if not l["legivel"]]
    originais = [l for l in linhas if l["erro"] is None and l["legivel"]]
    com_erro = [l for l in linhas if l["erro"] and l["legivel"]]
    print(f"\n== {tipo.nome} {args.origem[:-1]} ({len(linhas)} documentos, {sum(segundos) / len(segundos):.1f} s por documento)")
    print(f"Campos lidos iguais ao original:  {campos_ok}/{campos_total} ({100 * campos_ok / campos_total:.1f}%)")
    print(f"Imagem ilegível (pede nova foto/digitalização): {len(ilegiveis)}/{len(linhas)}")
    print(f"Originais com a mesma conclusão:  {sum(l['mesma_conclusao'] for l in originais)}/{len(originais)}")
    print(f"   aprovadas no digital e reprovadas no OCR (falso alarme): "
          f"{sum(l['valido_digital'] and not l['valido_ocr'] for l in originais)}/{sum(l['valido_digital'] for l in originais)}")
    if com_erro:
        print(f"Cópias com erro: apontado com o motivo certo: {sum(bool(l['erro_apontado']) for l in com_erro)}/{len(com_erro)}")
    piores = sorted(por_campo.items(), key=lambda i: i[1][0] / i[1][1])[:8]
    print("Campos mais difíceis: " + ", ".join(f"{k} {a}/{b}" for k, (a, b) in piores))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
