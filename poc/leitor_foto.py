"""Fotografia de certidão -> página plana, como se tivesse sido digitalizada.

1. Encontra a folha na foto (o quadrilátero claro maior, contra a mesa).
2. "Desentorta" a perspetiva para o tamanho A4.
3. Tira a luz desigual e as sombras (divide pela iluminação de fundo estimada).
Depois disso a página segue o mesmo caminho das digitalizadas (poc/leitor_nacional).
"""
from __future__ import annotations

import cv2
import numpy as np

A4 = (595.28, 841.89)  # pontos


def _ordenar(cantos: np.ndarray) -> np.ndarray:
    """Cima-esquerda, cima-direita, baixo-direita, baixo-esquerda."""
    c = cantos.reshape(4, 2).astype(np.float32)
    s, d = c.sum(axis=1), np.diff(c, axis=1).ravel()
    return np.array([c[np.argmin(s)], c[np.argmin(d)], c[np.argmax(s)], c[np.argmax(d)]], np.float32)


def _quadrilatero(mascara: np.ndarray, area_min: float) -> np.ndarray | None:
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(contornos, key=cv2.contourArea, reverse=True)[:3]:
        if cv2.contourArea(c) < area_min:
            break
        casco = cv2.convexHull(c)
        perimetro = cv2.arcLength(casco, True)
        for f in (0.02, 0.03, 0.05, 0.08):
            aprox = cv2.approxPolyDP(casco, f * perimetro, True)
            if len(aprox) == 4:
                return aprox.reshape(4, 2).astype(np.float32)
        # sem 4 cantos limpos (canto tapado/arredondado): retângulo rodado mínimo
        return cv2.boxPoints(cv2.minAreaRect(casco)).astype(np.float32)
    return None


def achar_folha(cinza: np.ndarray) -> np.ndarray | None:
    """Os 4 cantos da folha na foto (em píxeis da imagem), ou None se a folha ocupa a foto toda / não foi achada."""
    h, w = cinza.shape
    f = 1000 / max(h, w)
    peq = cv2.resize(cinza, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    peq = cv2.GaussianBlur(peq, (7, 7), 0)
    area_min = 0.15 * peq.size
    candidatos = []
    # a) folha mais clara que a mesa (Otsu), fechando o texto escuro dentro dela
    _, clara = cv2.threshold(peq, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    clara = cv2.morphologyEx(clara, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    clara = cv2.morphologyEx(clara, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    candidatos.append(_quadrilatero(clara, area_min))
    # b) bordas (mesa clara ou luz forte): Canny + engrossar
    bordas = cv2.dilate(cv2.Canny(peq, 30, 90), np.ones((5, 5), np.uint8))
    cheio = bordas.copy()
    cv2.floodFill(cheio, None, (0, 0), 255)
    dentro = cv2.bitwise_or(bordas, cv2.bitwise_not(cheio))
    candidatos.append(_quadrilatero(dentro, area_min))
    melhor = None
    for q in candidatos:
        if q is None:
            continue
        o = _ordenar(q)
        larg = (np.linalg.norm(o[1] - o[0]) + np.linalg.norm(o[2] - o[3])) / 2
        alt = (np.linalg.norm(o[3] - o[0]) + np.linalg.norm(o[2] - o[1])) / 2
        razao = alt / max(larg, 1)
        area = cv2.contourArea(o)
        if not 1.15 < razao < 1.75 or area > 0.97 * peq.size:
            continue
        nota = area - 3000 * abs(razao - A4[1] / A4[0]) * area / peq.size
        if melhor is None or nota > melhor[0]:
            melhor = (nota, o)
    return None if melhor is None else melhor[1] / f


def aplanar(cinza: np.ndarray, cantos: np.ndarray, dpi: int) -> np.ndarray:
    """Recorta a folha e desfaz a perspetiva, devolvendo uma página A4 em `dpi`."""
    lw, lh = int(round(A4[0] * dpi / 72)), int(round(A4[1] * dpi / 72))
    destino = np.array([[0, 0], [lw - 1, 0], [lw - 1, lh - 1], [0, lh - 1]], np.float32)
    m = cv2.getPerspectiveTransform(_ordenar(cantos), destino)
    return cv2.warpPerspective(cinza, m, (lw, lh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def uniformizar_luz(cinza: np.ndarray) -> np.ndarray:
    """Tira sombras e gradientes de luz: estima o papel sem tinta e divide por ele (papel fica branco por igual)."""
    peq = cv2.resize(cinza, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    fundo = cv2.morphologyEx(peq, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))  # apaga as letras
    fundo = cv2.medianBlur(fundo, 21)
    fundo = cv2.resize(fundo, (cinza.shape[1], cinza.shape[0]), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    plano = cinza.astype(np.float32) / np.maximum(fundo, 1) * 240
    return np.clip(plano, 0, 255).astype(np.uint8)


def eh_foto(largura_pt: float, altura_pt: float) -> bool:
    """Página que não tem proporção de A4/Carta: imagem de câmara, não digitalização."""
    razao = altura_pt / max(largura_pt, 1)
    return not (abs(razao - A4[1] / A4[0]) < 0.04 or abs(razao - 11 / 8.5) < 0.03)
