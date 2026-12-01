"""Mede a verificação completa: as regras encontram os erros do gabarito?

Uso:
  python -m poc.avaliar_regras --fonte gabarito   # regras sobre os valores reais (testa só as regras)
  python -m poc.avaliar_regras --fonte ocr        # leitura OCR + regras (o sistema completo)
Grava verificacao.json e resultado_verificacao.csv na pasta do lote.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

from poc.leitor import carregar_modelo, ler_documento

from poc.documentos import TIPOS
from poc.regras import resumo

MODELO = Path("documents/certidao_obito_erros")
ESPERADO = TIPOS["certidao_obito"].esperado  # mantido para quem importava daqui


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("pasta", nargs="?")
    parser.add_argument("--fonte", choices=("gabarito", "ocr"), default="ocr")
    parser.add_argument("--limite", type=int, default=0)
    parser.add_argument("--tipo", default="certidao_obito", choices=sorted(TIPOS))
    args = parser.parse_args()
    tipo = TIPOS[args.tipo]
    pasta = Path(args.pasta) if args.pasta else max((p for p in (tipo.pasta / "dataset").iterdir() if p.is_dir()), key=lambda p: p.name)
    modelo = carregar_modelo(tipo.pasta)
    docs = json.loads((pasta / "dataset.json").read_text(encoding="utf-8"))["documents"][: args.limite or None]
    linhas, saida = [], {}
    conta = Counter()
    inicio = time.time()
    for n, doc in enumerate(docs, 1):
        gt = json.loads((pasta / doc["ground_truth"]).read_text(encoding="utf-8"))
        if args.fonte == "gabarito":
            valores = {f["field_id"]: f["value"] for f in gt["fields"]}
        else:
            valores = {k: v["texto"] for k, v in ler_documento(pasta / doc["pdf"], modelo).items()}
        res = resumo(tipo.verificar(valores))
        saida[doc["pdf"]] = {"valores": valores, **res}
        real_erro = doc.get("error")
        previsto_invalido = not res["valido"]
        if real_erro:
            regra, campo = tipo.esperado[real_erro]
            motivo_ok = any(e["regra"] == regra and campo in e["campos"] for e in res["erros"])
            conta["erro_detectado" if previsto_invalido else "erro_perdido"] += 1
            conta["motivo_certo"] += motivo_ok
        else:
            conta["falso_alarme" if previsto_invalido else "valido_ok"] += 1
            motivo_ok = not previsto_invalido
        linhas.append([doc["pdf"], "COM ERRO" if real_erro else "VÁLIDO", real_erro or "",
                       "INVÁLIDO" if previsto_invalido else "VÁLIDO", "sim" if motivo_ok else "NÃO",
                       " | ".join(e["mensagem"] for e in res["erros"])])
        print(f"\r{n}/{len(docs)} documentos verificados", end="", flush=True)
    segundos = time.time() - inicio
    sufixo = "" if args.fonte == "ocr" else "_gabarito"
    (pasta / f"verificacao{sufixo}.json").write_text(json.dumps(saida, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    with (pasta / f"resultado_verificacao{sufixo}.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        w = csv.writer(handle, delimiter=";")
        w.writerow(["documento", "gabarito", "erro no gabarito", "sistema disse", "acertou", "erros apontados pelo sistema"])
        w.writerows(linhas)
    com_erro = conta["erro_detectado"] + conta["erro_perdido"]
    validos = conta["valido_ok"] + conta["falso_alarme"]
    print(f"\n\nFonte dos valores: {args.fonte}   ·   {segundos / len(docs):.1f} s por documento")
    print(f"Documentos com erro encontrados:   {conta['erro_detectado']}/{com_erro}")
    print(f"  ...com o motivo certo apontado:  {conta['motivo_certo']}/{com_erro}")
    print(f"Documentos válidos aprovados:      {conta['valido_ok']}/{validos}")
    print(f"Falsos alarmes (válido reprovado): {conta['falso_alarme']}/{validos}")
    for linha in linhas:
        if linha[4] == "NÃO":
            print("  ✗", linha[0], linha[1], linha[2], "→", linha[3], "|", linha[5][:200])


if __name__ == "__main__":
    main()
