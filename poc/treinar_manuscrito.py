"""Treina o TrOCR com recortes de campos manuscritos das certidões sintéticas (resposta certa no JSON de cada uma).

1. recortar: para cada PDF dos lotes indicados, isola a tinta e corta cada campo preenchido -> PNG + rótulo
2. treinar: ajusta o TrOCR (descodificador + últimas camadas do codificador) no processador do Mac
Uso: python -m poc.treinar_manuscrito LOTE [LOTE ...] [--epocas 1]
Saída: modelos/trocr-certidoes (usado automaticamente por poc/manuscrito.py)
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np

from poc import leitor
from poc.documentos import TIPOS
from poc.manuscrito import MODELO_AJUSTADO, MODELO_BASE

RECORTES = MODELO_AJUSTADO.parent / "recortes_manuscrito"


def _tipo_do_lote(lote: Path) -> str:
    for nome in TIPOS:
        if f"-{nome}-" in lote.name or lote.name.split("-", 1)[-1].startswith(nome):
            return nome
    return "certidao_obito" if "obito" in lote.name else "certidao_nascimento"


def recortar(lotes: list[Path]) -> list[dict]:
    RECORTES.mkdir(parents=True, exist_ok=True)
    itens = []
    for lote in lotes:
        tipo = _tipo_do_lote(lote)
        modelo = leitor.carregar_modelo(TIPOS[tipo].pasta)
        for pdf in sorted(lote.glob("synthetic_*.pdf")):
            verdade = {f["field_id"]: f["value"] for f in json.loads(pdf.with_suffix(".json").read_text())["fields"]}
            _, tinta, _ = leitor.preparar_imagem(leitor.renderizar(pdf, modelo.dpi), modelo)
            for campo in modelo.mapping["fields"]:
                fid, valor = campo["field_id"], verdade.get(campo["field_id"])
                if fid in leitor.SKIP_FIELDS or not valor:
                    continue
                img = leitor._preparar_recorte(tinta, campo["bbox"])
                if img is None:
                    continue
                arq = RECORTES / f"{lote.name}_{pdf.stem}_{fid}.png"
                cv2.imwrite(str(arq), img)
                itens.append({"arquivo": str(arq), "texto": str(valor), "campo": fid})
        print(f"{lote.name}: {len(itens)} recortes até agora", flush=True)
    (RECORTES / "rotulos.json").write_text(json.dumps(itens, ensure_ascii=False), encoding="utf-8")
    return itens


def _variar(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Pequenas variações (inclinação, escala, desfoque, traço) para o modelo não decorar os recortes."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-2, 2), rng.uniform(0.9, 1.1))
    img = cv2.warpAffine(img, m, (w, h), borderValue=255)
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    if rng.random() < 0.3:
        img = cv2.erode(img, np.ones((2, 2), np.uint8))
    return img


def _distancia(a: str, b: str) -> int:
    ant = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        atual = [i]
        for j, cb in enumerate(b, 1):
            atual.append(min(ant[j] + 1, atual[j - 1] + 1, ant[j - 1] + (ca != cb)))
        ant = atual
    return ant[-1]


def treinar(itens: list[dict], epocas: float, lote: int = 8) -> None:
    import torch
    from PIL import Image
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    torch.manual_seed(0)
    rng = random.Random(0)
    proc = TrOCRProcessor.from_pretrained(MODELO_BASE)
    modelo = VisionEncoderDecoderModel.from_pretrained(MODELO_BASE)
    modelo.config.decoder_start_token_id = proc.tokenizer.cls_token_id
    modelo.config.pad_token_id = proc.tokenizer.pad_token_id
    modelo.config.eos_token_id = proc.tokenizer.sep_token_id
    for p in modelo.encoder.parameters():  # codificador congelado, menos as 2 últimas camadas
        p.requires_grad = False
    for camada in modelo.encoder.encoder.layer[-2:]:
        for p in camada.parameters():
            p.requires_grad = True
    otim = torch.optim.AdamW([p for p in modelo.parameters() if p.requires_grad], lr=5e-5, weight_decay=0.01)
    rng.shuffle(itens)
    teste, treino = itens[:150], itens[150:]
    passos = int(len(treino) * epocas / lote)
    agenda = torch.optim.lr_scheduler.OneCycleLR(otim, max_lr=5e-5, total_steps=passos, pct_start=0.05)

    def pixels(grupo, variar):
        imgs = []
        for it in grupo:
            img = cv2.imread(it["arquivo"], cv2.IMREAD_GRAYSCALE)
            imgs.append(Image.fromarray(_variar(img, rng) if variar else img).convert("RGB"))
        return proc(images=imgs, return_tensors="pt").pixel_values

    def avaliar():
        modelo.eval()
        erros = total = certos = 0
        with torch.no_grad():
            for i in range(0, len(teste), 16):
                g = teste[i:i + 16]
                saida = modelo.generate(pixels(g, False), max_new_tokens=64, num_beams=1)
                for it, t in zip(g, proc.batch_decode(saida, skip_special_tokens=True)):
                    erros += _distancia(t.strip(), it["texto"]); total += len(it["texto"])
                    certos += t.strip() == it["texto"]
        modelo.train()
        return erros / max(total, 1), certos / len(teste)

    cer, exatos = avaliar()
    print(f"antes: erro por letra {cer:.1%}, campos exatos {exatos:.0%}", flush=True)
    modelo.train()
    inicio, ordem, perdas = time.time(), [], []
    for passo in range(passos):
        if not ordem:
            ordem = list(range(len(treino))); rng.shuffle(ordem)
        g = [treino[ordem.pop()] for _ in range(min(lote, len(ordem)))]
        rot = proc.tokenizer([it["texto"] for it in g], padding=True, truncation=True, max_length=64,
                             return_tensors="pt").input_ids
        rot[rot == proc.tokenizer.pad_token_id] = -100
        perda = modelo(pixel_values=pixels(g, True), labels=rot).loss
        perda.backward()
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
        otim.step(); agenda.step(); otim.zero_grad()
        perdas.append(perda.item())
        if (passo + 1) % 100 == 0 or passo + 1 == passos:
            falta = (time.time() - inicio) / (passo + 1) * (passos - passo - 1)
            print(f"passo {passo + 1}/{passos}  perda {np.mean(perdas[-100:]):.3f}  falta ~{falta / 60:.0f} min", flush=True)
    cer, exatos = avaliar()
    print(f"depois: erro por letra {cer:.1%}, campos exatos {exatos:.0%}", flush=True)
    MODELO_AJUSTADO.mkdir(parents=True, exist_ok=True)
    modelo.save_pretrained(MODELO_AJUSTADO, safe_serialization=True)
    proc.save_pretrained(MODELO_AJUSTADO)
    print(f"modelo guardado em {MODELO_AJUSTADO}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("lotes", nargs="*", type=Path)
    ap.add_argument("--epocas", type=float, default=1.0)
    ap.add_argument("--reaproveitar", action="store_true", help="usa os recortes já feitos")
    args = ap.parse_args()
    if args.reaproveitar:
        itens = json.loads((RECORTES / "rotulos.json").read_text(encoding="utf-8"))
    else:
        itens = recortar(args.lotes)
    print(f"{len(itens)} recortes", flush=True)
    treinar(itens, args.epocas)


if __name__ == "__main__":
    main()
