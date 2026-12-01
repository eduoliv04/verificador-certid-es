"""Cria versões "digitalizadas" (passadas no scanner) de certidões eletrônicas reais.

Cada página vira uma imagem (sem texto digital), com os efeitos de um scanner: tom do papel,
sombra, ruído, desfoque, compressão JPEG e folha um pouco torta. Usa os filtros do gerador
(leve / médio / forte) e acrescenta uma inclinação maior, como acontece com folha mal colocada.

Uso: python -m poc.digitalizar --tipo certidao_casamento --pasta "../Certidoes de casamento" [--quantidade 30]
Também digitaliza as cópias com erro proposital (reais_com_erros), uma por tipo de erro.
Saída: documents/<tipo>/reais_digitalizadas/{originais,com_erros}/*.pdf + gabarito.json
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import cv2
import fitz
import numpy as np

from poc.documentos import TIPOS
from src.document_filters import apply_document_filters

PRESETS = ("light", "medium", "strong")


def digitalizar(origem: Path, destino: Path, rng: random.Random, preset: str, dpi: int = 200,
                cinza: bool = False) -> dict:
    inclinacao = rng.uniform(-1.5, 1.5)
    info = {"preset": preset, "dpi": dpi, "cinza": cinza, "inclinacao_extra": round(inclinacao, 2)}
    saida = fitz.open()
    with fitz.open(origem) as doc:
        for pagina in doc:
            pix = pagina.get_pixmap(dpi=dpi, alpha=False)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            img, meta = apply_document_filters(img, rng=rng, preset=preset)
            h, w = img.shape[:2]
            m = cv2.getRotationMatrix2D((w / 2 + rng.uniform(-20, 20), h / 2), inclinacao, 1.0)
            m[:, 2] += (rng.uniform(-15, 15), rng.uniform(-15, 15))  # folha deslocada no vidro
            img = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(245, 245, 245))
            if cinza:
                img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, meta["jpeg_quality"]])
            nova = saida.new_page(width=pagina.rect.width, height=pagina.rect.height)
            nova.insert_image(nova.rect, stream=jpg.tobytes())
    destino.parent.mkdir(parents=True, exist_ok=True)
    saida.save(destino, deflate=True)
    saida.close()
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tipo", required=True, choices=sorted(TIPOS))
    ap.add_argument("--pasta", required=True, help="pasta com as certidões eletrônicas originais")
    ap.add_argument("--quantidade", type=int, default=30, help="quantas originais digitalizar (0 = todas)")
    ap.add_argument("--semente", type=int, default=500)
    args = ap.parse_args()
    rng = random.Random(args.semente)
    raiz = TIPOS[args.tipo].pasta / "reais_digitalizadas"
    shutil.rmtree(raiz, ignore_errors=True)
    gabarito = []

    pdfs = sorted(Path(args.pasta).glob("*.pdf"))
    if args.quantidade:
        pdfs = sorted(rng.sample(pdfs, min(args.quantidade, len(pdfs))))
    for n, pdf in enumerate(pdfs):
        preset, cinza = PRESETS[n % 3], rng.random() < 0.3
        info = digitalizar(pdf, raiz / "originais" / pdf.name, rng, preset, cinza=cinza)
        gabarito.append({"arquivo": f"originais/{pdf.name}", "origem": str(pdf), "erro": None} | info)

    erros = TIPOS[args.tipo].pasta / "reais_com_erros"
    gab_erros = json.loads((erros / "gabarito.json").read_text(encoding="utf-8")) if (erros / "gabarito.json").exists() else []
    vistos: set[str] = set()
    for n, item in enumerate(gab_erros):  # uma cópia por tipo de erro
        if item["erro"] in vistos:
            continue
        vistos.add(item["erro"])
        preset, cinza = PRESETS[n % 3], rng.random() < 0.3
        info = digitalizar(erros / item["arquivo"], raiz / "com_erros" / item["arquivo"], rng, preset, cinza=cinza)
        gabarito.append({"arquivo": f"com_erros/{item['arquivo']}", "origem": item["origem"], "erro": item["erro"]} | info)
    (raiz / "gabarito.json").write_text(json.dumps(gabarito, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{args.tipo}: {len(pdfs)} originais + {len(vistos)} com erro digitalizadas em {raiz}")


if __name__ == "__main__":
    main()
