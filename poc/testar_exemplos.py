"""Passa cada ficheiro da pasta exemplos/ pelo verificador (o mesmo caminho do site) e compara com o
resultado esperado, que está no nome do ficheiro: ..._ESPERADO-valida.pdf ou ..._ESPERADO-erro-<campo>.pdf.

Uso:  python -m poc.testar_exemplos [pasta]
As certidões manuscritas precisam do modelo de escrita à mão (modelos/trocr-certidoes); sem ele são saltadas.
"""
from __future__ import annotations

import io
import sys
import time
from pathlib import Path

from fastapi import UploadFile
from starlette.requests import Request

from poc.manuscrito import MODELO_AJUSTADO
from poc.web import verificar_documento

RAIZ = Path(__file__).resolve().parent.parent


def _verificar(arquivo: Path) -> dict:
    pedido = Request({"type": "http", "method": "POST", "path": "/api/verificar", "headers": []})
    envio = UploadFile(file=io.BytesIO(arquivo.read_bytes()), filename=arquivo.name)
    return verificar_documento(pedido, envio)


def main() -> int:
    pasta = Path(sys.argv[1]) if len(sys.argv) > 1 else RAIZ / "exemplos"
    tem_manuscrito = (MODELO_AJUSTADO / "model.safetensors").exists()
    certos = falhas = saltados = 0
    for arquivo in sorted(p for p in pasta.iterdir() if p.suffix.lower() in {".pdf", ".jpg", ".jpeg", ".png"}):
        if "manuscrita" in arquivo.name and not tem_manuscrito:
            print(f"  saltado  {arquivo.name}  (falta o modelo de escrita à mão)")
            saltados += 1
            continue
        esperado = arquivo.stem.split("ESPERADO-")[-1]
        inicio = time.time()
        r = _verificar(arquivo)
        if not r.get("suportado"):
            obtido = "nao-suportado"
        elif r["valido"]:
            obtido = "valida"
        else:
            obtido = "erro: " + ", ".join(e["regra"] for e in r["erros"])
        ok = (esperado == "valida") == (obtido == "valida")
        certos += ok
        falhas += not ok
        print(f"  {'certo ' if ok else 'FALHOU'}  {arquivo.name}  ->  {obtido}  ({time.time() - inicio:.0f} s)")
    print(f"\n{certos} certos, {falhas} falhados, {saltados} saltados")
    return 1 if falhas else 0


if __name__ == "__main__":
    raise SystemExit(main())
