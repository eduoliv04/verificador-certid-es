"""Cria versões "fotografadas" (tiradas com o telemóvel) de certidões eletrônicas reais.

Diferente da digitalização, a foto mostra a folha em cima de uma mesa, de lado (perspetiva), rodada,
com luz desigual, sombra (mão/telemóvel), cor da lâmpada, desfoque, ruído e compressão JPEG.
Cada página vira uma foto; o PDF de saída tem uma foto por página (como as apps de câmara/WhatsApp).

Uso: python -m poc.fotografar --tipo certidao_casamento --pasta "../Certidoes de casamento" [--quantidade 30]
Saída: documents/<tipo>/reais_fotografadas/{originais,com_erros}/*.pdf + gabarito.json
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

NIVEIS = ("leve", "medio", "forte")
# nível -> (desvio dos cantos em fração da folha, rotação máx. em graus, desfoque, ruído, qualidade JPEG, prob. sombra)
PARAMETROS = {"leve": (0.03, 3, 0.6, 3, 88, 0.4), "medio": (0.06, 6, 0.9, 5, 78, 0.6),
              "forte": (0.10, 10, 1.3, 8, 68, 0.85)}
FOTO_L, FOTO_A = 2400, 3200  # foto de 7,7 megapíxeis, ao alto (3:4)


def _mesa(rng: random.Random) -> np.ndarray:
    """Fundo: madeira, tampo cinzento ou escuro, com textura suave."""
    cores = [(60, 90, 140), (45, 70, 110), (110, 110, 110), (40, 40, 45), (150, 160, 170), (80, 120, 160)]
    cor = np.array(rng.choice(cores), np.float32)
    nr = np.random.default_rng(rng.randrange(1 << 30))
    textura = cv2.resize(nr.normal(0, 1, (FOTO_A // 40, FOTO_L // 8)).astype(np.float32), (FOTO_L, FOTO_A))
    fundo = cor[None, None, :] * (1 + 0.08 * textura[:, :, None])
    return np.clip(fundo + nr.normal(0, 4, fundo.shape), 0, 255).astype(np.float32)


def _foto(pagina_bgr: np.ndarray, rng: random.Random, nivel: str) -> np.ndarray:
    desvio, rot_max, desfoque, ruido, qualidade, p_sombra = PARAMETROS[nivel]
    h, w = pagina_bgr.shape[:2]
    # tamanho da folha na foto: 72-88% da altura
    alt = FOTO_A * rng.uniform(0.72, 0.88)
    larg = alt * w / h
    cx, cy = FOTO_L / 2 + rng.uniform(-0.05, 0.05) * FOTO_L, FOTO_A / 2 + rng.uniform(-0.04, 0.04) * FOTO_A
    cantos = np.array([[-larg / 2, -alt / 2], [larg / 2, -alt / 2], [larg / 2, alt / 2], [-larg / 2, alt / 2]], np.float32)
    # perspetiva: telemóvel inclinado (um lado da folha fica mais estreito) + cantos tremidos
    inclina = rng.uniform(-desvio, desvio)
    cantos[0, 0] += inclina * larg; cantos[1, 0] -= inclina * larg
    for c in cantos:
        c += (rng.uniform(-desvio, desvio) * larg * 0.5, rng.uniform(-desvio, desvio) * alt * 0.5)
    ang = np.radians(rng.uniform(-rot_max, rot_max))
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], np.float32)
    cantos = cantos @ rot.T + (cx, cy)
    origem = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    m = cv2.getPerspectiveTransform(origem, cantos.astype(np.float32))
    folha = cv2.warpPerspective(pagina_bgr.astype(np.float32), m, (FOTO_L, FOTO_A))
    mascara = cv2.warpPerspective(np.ones((h, w), np.float32), m, (FOTO_L, FOTO_A))
    mascara = cv2.GaussianBlur(mascara, (5, 5), 0)[:, :, None]
    img = folha * mascara + _mesa(rng) * (1 - mascara)

    # luz: gradiente de um lado para o outro + vinheta + cor da lâmpada
    yy, xx = np.mgrid[0:FOTO_A, 0:FOTO_L].astype(np.float32)
    ang_luz = rng.uniform(0, 2 * np.pi)
    grad = (np.cos(ang_luz) * (xx / FOTO_L - 0.5) + np.sin(ang_luz) * (yy / FOTO_A - 0.5))
    luz = 1 - rng.uniform(0.1, 0.35) * (grad + 0.5)
    vinheta = 1 - 0.25 * (((xx - FOTO_L / 2) / FOTO_L) ** 2 + ((yy - FOTO_A / 2) / FOTO_A) ** 2) * 2
    img *= (luz * vinheta)[:, :, None]
    if rng.random() < p_sombra:  # sombra da mão / do telemóvel: mancha escura de bordas suaves
        sombra = np.zeros((FOTO_A, FOTO_L), np.float32)
        base = (rng.uniform(0, FOTO_L), rng.choice([0, FOTO_A]))
        pts = np.array([base] + [(rng.uniform(0, FOTO_L), rng.uniform(0.2, 0.8) * FOTO_A) for _ in range(3)], np.int32)
        cv2.fillPoly(sombra, [cv2.convexHull(pts)], 1.0)
        sombra = cv2.GaussianBlur(sombra, (0, 0), rng.uniform(40, 120))
        img *= (1 - rng.uniform(0.25, 0.45) * sombra)[:, :, None]
    quente = rng.uniform(0.0, 0.10)
    img *= np.array([1 - quente, 1.0, 1 + quente * 0.5], np.float32)  # BGR: lâmpada amarelada
    img = cv2.GaussianBlur(img, (0, 0), desfoque * rng.uniform(0.7, 1.2))
    if nivel == "forte" and rng.random() < 0.3:  # mão tremida
        k = np.zeros((7, 7), np.float32); k[3, :] = 1 / 7
        img = cv2.filter2D(img, -1, cv2.warpAffine(k, cv2.getRotationMatrix2D((3, 3), rng.uniform(0, 180), 1), (7, 7)))
    nr = np.random.default_rng(rng.randrange(1 << 30))
    img = np.clip(img + nr.normal(0, ruido, img.shape), 0, 255).astype(np.uint8)
    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, qualidade])
    return jpg


def fotografar(origem: Path, destino: Path, rng: random.Random, nivel: str) -> dict:
    saida = fitz.open()
    with fitz.open(origem) as doc:
        for n, pagina in enumerate(doc):
            if n > 1:
                break
            pix = pagina.get_pixmap(dpi=220, alpha=False)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            papel = np.array([rng.uniform(225, 250)] * 3, np.float32) * np.array([0.97, 0.99, 1.0])
            img = (img.astype(np.float32) / 255 * papel).astype(np.uint8)  # papel não é branco puro
            jpg = _foto(img, rng, nivel)
            nova = saida.new_page(width=FOTO_L * 72 / 300, height=FOTO_A * 72 / 300)
            nova.insert_image(nova.rect, stream=jpg.tobytes())
    destino.parent.mkdir(parents=True, exist_ok=True)
    saida.save(destino, deflate=True)
    saida.close()
    return {"nivel": nivel}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tipo", required=True, choices=sorted(TIPOS))
    ap.add_argument("--pasta", required=True, help="pasta com as certidões eletrônicas originais")
    ap.add_argument("--quantidade", type=int, default=30, help="quantas originais fotografar (0 = todas)")
    ap.add_argument("--semente", type=int, default=700)
    args = ap.parse_args()
    rng = random.Random(args.semente)
    raiz = TIPOS[args.tipo].pasta / "reais_fotografadas"
    shutil.rmtree(raiz, ignore_errors=True)
    gabarito = []
    pdfs = sorted(Path(args.pasta).glob("*.pdf"))
    if args.quantidade:
        pdfs = sorted(rng.sample(pdfs, min(args.quantidade, len(pdfs))))
    for n, pdf in enumerate(pdfs):
        info = fotografar(pdf, raiz / "originais" / pdf.name, rng, NIVEIS[n % 3])
        gabarito.append({"arquivo": f"originais/{pdf.name}", "origem": str(pdf), "erro": None} | info)
    erros = TIPOS[args.tipo].pasta / "reais_com_erros"
    gab_erros = json.loads((erros / "gabarito.json").read_text(encoding="utf-8")) if (erros / "gabarito.json").exists() else []
    vistos: set[str] = set()
    for n, item in enumerate(gab_erros):  # uma cópia por tipo de erro
        if item["erro"] in vistos:
            continue
        vistos.add(item["erro"])
        info = fotografar(erros / item["arquivo"], raiz / "com_erros" / item["arquivo"], rng, NIVEIS[n % 3])
        gabarito.append({"arquivo": f"com_erros/{item['arquivo']}", "origem": item["origem"], "erro": item["erro"]} | info)
    (raiz / "gabarito.json").write_text(json.dumps(gabarito, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{args.tipo}: {len(pdfs)} originais + {len(vistos)} com erro fotografadas em {raiz}")


if __name__ == "__main__":
    main()
