"""Leitura de letra à mão com o TrOCR (Microsoft), modelo local em ocrsd-main/modelos/.

O TrOCR lê uma linha de texto por vez: recebe o recorte de um campo e devolve o texto.
Corre no Mac (MPS, se houver; senão CPU). Nada é enviado para fora.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
MODELO_BASE = RAIZ / "modelos" / "trocr-base-handwritten"
MODELO_AJUSTADO = RAIZ / "modelos" / "trocr-certidoes"  # depois do treino com recortes das certidões


def pasta_modelo() -> Path:
    return MODELO_AJUSTADO if (MODELO_AJUSTADO / "model.safetensors").exists() else MODELO_BASE


@lru_cache(maxsize=2)
def _carregar(pasta: str):
    import torch
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    processador = TrOCRProcessor.from_pretrained(pasta)
    modelo = VisionEncoderDecoderModel.from_pretrained(pasta).eval()
    modelo.config.decoder_start_token_id = processador.tokenizer.cls_token_id
    modelo.config.pad_token_id = processador.tokenizer.pad_token_id
    disp = "cpu"  # MPS no macOS 13 não suporta uma operação do generate (isin com inteiros)
    return processador, modelo.to(disp), disp


def ler_linhas(imagens: list[np.ndarray], pasta: Path | None = None) -> list[tuple[str, float]]:
    """Lê vários recortes (cinza ou cor, fundo claro). Devolve (texto, confiança 0-1) para cada um."""
    import torch
    from PIL import Image
    if not imagens:
        return []
    processador, modelo, disp = _carregar(str(pasta or pasta_modelo()))
    pil = [Image.fromarray(i).convert("RGB") for i in imagens]
    px = processador(images=pil, return_tensors="pt").pixel_values.to(disp)
    with torch.no_grad():
        saida = modelo.generate(px, max_new_tokens=64, num_beams=1, output_scores=True,
                                return_dict_in_generate=True)
    textos = processador.batch_decode(saida.sequences, skip_special_tokens=True)
    # probabilidade de cada símbolo escolhido (leitura gulosa: o mais provável a cada passo)
    passos = torch.stack([torch.log_softmax(sc, dim=-1).max(dim=-1).values for sc in saida.scores], dim=1)
    validos = saida.sequences[:, 1:] != processador.tokenizer.pad_token_id
    # confiança = probabilidade do símbolo mais duvidoso (como o EasyOCR: um carácter incerto basta)
    confs = [float(torch.exp(p[v].min())) if v.any() else 0.0 for p, v in zip(passos, validos)]
    return [(t.strip(), float(c)) for t, c in zip(textos, confs)]
