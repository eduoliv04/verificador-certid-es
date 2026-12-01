"""Leitura campo a campo de uma certidão (OCR com visão computacional).

Passos para cada documento:
1. Converte a página do PDF em imagem (mesma resolução do mapeamento).
2. Compara com o modelo em branco e guarda só o que foi escrito por cima
   (some a moldura das caixas, o fundo e a marca d'água).
3. Recorta cada campo do mapeamento, limpa e amplia o recorte.
4. Lê o texto com EasyOCR e faz uma limpeza simples conforme o tipo do campo.

O resultado é um dicionário {campo: {"texto", "confianca"}}.
"""
from __future__ import annotations

import functools
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import cv2
import fitz
import numpy as np

UF_VALUES = ("AC", "AL", "AP", "AM", "BA", "CE", "DF", "ES", "GO", "MA", "MT", "MS", "MG", "PA", "PB",
             "PR", "PE", "PI", "RJ", "RN", "RS", "RO", "RR", "SC", "SP", "SE", "TO")
# Confusões típicas do OCR em campos que só aceitam números.
DIGIT_FIX = str.maketrans({"O": "0", "o": "0", "D": "0", "Q": "0", "I": "1", "l": "1", "|": "1", "i": "1",
                           "Z": "2", "z": "2", "S": "5", "s": "5", "B": "8", "G": "6", "g": "9", "T": "7"})
NUMERIC_TYPES = {"integer", "digit_sequence"}
SKIP_FIELDS = {"causa_morte"}  # o OCRSD não gera esse campo


@dataclass
class Modelo:
    template: Path
    mapping: dict

    @property
    def dpi(self) -> int:
        return int(self.mapping.get("dpi", 300))


@functools.lru_cache(maxsize=1)
def _reader():
    import easyocr
    return easyocr.Reader(["pt"], gpu=False, verbose=False)


def carregar_modelo(pasta_modelo: Path) -> Modelo:
    info = json.loads((pasta_modelo / "modelo.json").read_text(encoding="utf-8"))
    mapping = json.loads((pasta_modelo / "mappings" / f"{info['active_mapping']}.json").read_text(encoding="utf-8"))
    return Modelo(pasta_modelo / "template.pdf", mapping)


def renderizar(pdf: Path, dpi: int) -> np.ndarray:
    with fitz.open(pdf) as doc:
        pix = doc[0].get_pixmap(dpi=dpi, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


@functools.lru_cache(maxsize=4)
def _template_image(template: str, dpi: int) -> np.ndarray:
    return renderizar(Path(template), dpi)


def _cinza_reduzido(img: np.ndarray, fator: float) -> np.ndarray:
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None, fx=fator, fy=fator, interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(g, (5, 5), 0).astype(np.float32)


def alinhar(doc: np.ndarray, base: np.ndarray) -> tuple[np.ndarray, dict]:
    """Endireita a página (rotação + deslocamento) para coincidir com o modelo em branco.

    Documentos escaneados vêm levemente girados ou deslocados; sem isso as molduras das
    caixas não somem e os recortes dos campos saem tortos. Procura primeiro em baixa
    resolução e refina em resolução média.
    """
    if base.shape != doc.shape:
        doc = cv2.resize(doc, (base.shape[1], base.shape[0]), interpolation=cv2.INTER_AREA)
    w = np.eye(2, 3, dtype=np.float32)
    criterio = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-6)
    anterior = None
    try:
        for fator in (0.2, 0.5):
            if anterior is not None:
                w[:, 2] *= fator / anterior
            _, w = cv2.findTransformECC(_cinza_reduzido(base, fator), _cinza_reduzido(doc, fator), w,
                                        cv2.MOTION_EUCLIDEAN, criterio, None, 5)
            anterior = fator
    except cv2.error:
        return doc, {"angulo": 0.0, "dx": 0.0, "dy": 0.0, "alinhado": False}
    w[:, 2] /= anterior
    angulo = float(np.degrees(np.arctan2(w[1, 0], w[0, 0])))
    info = {"angulo": round(angulo, 3), "dx": round(float(w[0, 2]), 1), "dy": round(float(w[1, 2]), 1), "alinhado": True}
    if abs(angulo) > 5 or abs(w[0, 2]) > 150 or abs(w[1, 2]) > 150:  # resultado absurdo: não mexe
        info["alinhado"] = False
        return doc, info
    if abs(angulo) < 0.01 and abs(w[0, 2]) < 0.6 and abs(w[1, 2]) < 0.6:  # já está no lugar
        return doc, info
    out = cv2.warpAffine(doc, w, (base.shape[1], base.shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_REPLICATE)
    return out, info


def _fundo(canal: np.ndarray) -> np.ndarray:
    """Cor do papel em cada ponto (tira as letras com um "máximo" em janela grande)."""
    pequeno = cv2.resize(canal, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    fundo = cv2.GaussianBlur(cv2.dilate(pequeno, np.ones((11, 11), np.uint8)), (0, 0), 3)
    return cv2.resize(fundo, (canal.shape[1], canal.shape[0]), interpolation=cv2.INTER_LINEAR)


def _escuridao(img: np.ndarray) -> np.ndarray:
    """0 = cor do papel naquele ponto, 1 = preto. Ignora papel amarelado, sombra e brilho."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return np.clip(1 - g / np.maximum(_fundo(g), 1), 0, 1)


def _azul(img: np.ndarray) -> np.ndarray:
    """Quanto o ponto é mais escuro no vermelho do que no azul, ou seja, o quanto é tinta azul."""
    b, r = (img[:, :, c].astype(np.float32) for c in (0, 2))
    esc_b = 1 - b / np.maximum(_fundo(b), 1)
    esc_r = 1 - r / np.maximum(_fundo(r), 1)
    return np.clip(esc_r - esc_b, 0, 1)


@dataclass
class _ModeloEscuro:
    escuridao: np.ndarray
    azul: np.ndarray
    linhas: np.ndarray  # onde ficam as molduras das caixas (com folga)


@functools.lru_cache(maxsize=4)
def _escuridao_modelo(template: str, dpi: int) -> _ModeloEscuro:
    base = _template_image(template, dpi)
    esc = _escuridao(base)
    forte = (esc > 0.3).astype(np.uint8)
    linhas = (cv2.morphologyEx(forte, cv2.MORPH_OPEN, np.ones((1, 41), np.uint8))
              | cv2.morphologyEx(forte, cv2.MORPH_OPEN, np.ones((41, 1), np.uint8)))
    return _ModeloEscuro(esc, cv2.dilate(_azul(base), np.ones((3, 3), np.uint8)),
                         cv2.dilate(linhas, np.ones((9, 9), np.uint8)) > 0)


def tinta_normalizada(doc: np.ndarray, modelo: _ModeloEscuro) -> np.ndarray:
    """Imagem branca com só o que foi escrito, em preto — funciona com tons, sombra e ruído.

    Longe das molduras: tira do documento o que o modelo já tem (comparando tons).
    Em cima das molduras: usa a cor — o preenchimento azul se separa da linha preta,
    então a base das letras que encosta na linha não é cortada.
    """
    tinta = np.clip(_escuridao(doc) - modelo.escuridao, 0, 1) * 3
    cor = np.clip((_azul(doc) - modelo.azul) * 2, 0, 1) * 1.5
    tinta[modelo.linhas] = cor[modelo.linhas]
    tinta = np.clip(tinta, 0, 1)
    tinta[tinta < 0.3] = 0  # ruído de scanner e restos da marca d'água
    out = cv2.medianBlur((255 - tinta * 255).astype(np.uint8), 3)
    # apaga pontinhos soltos (sobras das molduras e do ruído), mantendo pingos e acentos
    n, rotulos, stats, _ = cv2.connectedComponentsWithStats((out < 160).astype(np.uint8), connectivity=8)
    pequenos = np.where(stats[:, cv2.CC_STAT_AREA] < 10)[0]
    pequenos = pequenos[pequenos > 0]
    if len(pequenos):
        out[np.isin(rotulos, pequenos)] = 255
    return out


def eh_pdf_digital(doc: np.ndarray, base: np.ndarray) -> bool:
    """True quando o documento é o PDF original (fundo idêntico ao modelo), sem cara de escaneado."""
    if base.shape != doc.shape:
        return False
    iguais = (cv2.absdiff(doc, base).max(axis=2) <= 3).mean()
    return bool(iguais > 0.85)


def _tinta(doc: np.ndarray, base: np.ndarray) -> np.ndarray:
    """(Método da versão 1) Imagem branca com só o que foi escrito sobre o modelo, em preto."""
    if base.shape != doc.shape:
        base = cv2.resize(base, (doc.shape[1], doc.shape[0]))
    diff = cv2.absdiff(doc, base).max(axis=2)
    mask = diff > 60
    out = np.full(diff.shape, 255, np.uint8)
    # mantém a intensidade original para bordas suaves das letras
    gray = cv2.cvtColor(doc, cv2.COLOR_BGR2GRAY)
    out[mask] = np.minimum(gray[mask], 90)
    return out


def _preparar_recorte(tinta: np.ndarray, bbox: list[int]) -> np.ndarray | None:
    x1, y1, x2, y2 = bbox
    h, w = tinta.shape
    # pequena folga: o texto às vezes passa da borda da caixa
    crop = tinta[max(0, y1 - 6):min(h, y2 + 10), max(0, x1 - 4):min(w, x2 + 4)]
    if crop.size == 0 or (crop < 128).sum() < 15:
        return None
    crop = cv2.copyMakeBorder(crop, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    return cv2.resize(crop, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)


def _em_ordem_de_leitura(result: list) -> list:
    """Ordena os pedaços lidos em linhas (de cima para baixo) e, em cada linha, da esquerda para a direita."""
    def caixa(item):
        ys = [p[1] for p in item[0]]
        return min(ys), max(ys), min(p[0] for p in item[0])
    linhas: list[list] = []
    for item in sorted(result, key=lambda it: (caixa(it)[0] + caixa(it)[1]) / 2):
        y1, y2, _ = caixa(item)
        centro, altura = (y1 + y2) / 2, max(1.0, y2 - y1)
        if linhas:
            ly1 = min(caixa(i)[0] for i in linhas[-1])
            ly2 = max(caixa(i)[1] for i in linhas[-1])
            if abs(centro - (ly1 + ly2) / 2) < 0.5 * max(altura, ly2 - ly1):
                linhas[-1].append(item)
                continue
        linhas.append([item])
    return [item for linha in linhas for item in sorted(linha, key=lambda it: caixa(it)[2])]


def _ler(img: np.ndarray, numerico: bool) -> tuple[str, float]:
    kwargs = {"allowlist": "0123456789.-:/"} if numerico else {}
    result = _reader().readtext(img, detail=1, paragraph=False, **kwargs)
    if not result:
        return "", 0.0
    texto = " ".join(item[1] for item in _em_ordem_de_leitura(result))
    confianca = float(min(item[2] for item in result))
    return texto, confianca


def _sem_acento(texto: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn")


# letras que o OCR costuma trocar entre si
PARECIDAS = {"E": "F", "F": "E", "B": "P8", "P": "BR", "R": "P", "O": "DQ0", "D": "O0", "I": "L1", "L": "I", "C": "G",
             "G": "C", "U": "V", "V": "U", "M": "N", "N": "M", "S": "5", "T": "I"}


def _uf_mais_parecida(letras: str) -> str:
    if len(letras) != 2 or letras in UF_VALUES:
        return letras
    candidatas = {a + b for a in letras[0] + PARECIDAS.get(letras[0], "") for b in letras[1] + PARECIDAS.get(letras[1], "")}
    validas = sorted(c for c in candidatas if c in UF_VALUES)
    return validas[0] if len(validas) == 1 else letras  # só corrige quando não há dúvida


def _eh_cpf(fid: str) -> bool:
    """CPF do registrado ("cpf") ou de cada cônjuge ("conjuge1_cpf", "conjuge2_cpf")."""
    return fid == "cpf" or fid.endswith("_cpf")


def _regime_mais_parecido(texto: str) -> str:
    """Regime de bens é uma lista fechada: a letra à mão lida torta ("COMunho ParCIIAL DE being") vira o regime
    mais parecido, mas só quando não há dúvida (bem parecido e claramente à frente do segundo)."""
    import difflib
    from poc.regras_casamento import REGIMES
    chave = re.sub(r"\s+", " ", re.sub(r"[^A-Z ]", "", _sem_acento(texto).upper())).strip()
    if chave in REGIMES or len(chave) < 8:
        return texto
    notas = sorted(((difflib.SequenceMatcher(None, chave, r).ratio(), r) for r in REGIMES), reverse=True)
    if notas[0][0] >= 0.6 and notas[0][0] - notas[1][0] >= 0.08:
        return REGIMES_ESCRITA.get(notas[0][1], notas[0][1])
    return texto


REGIMES_ESCRITA = {"COMUNHAO PARCIAL DE BENS": "COMUNHÃO PARCIAL DE BENS",
                   "COMUNHAO UNIVERSAL DE BENS": "COMUNHÃO UNIVERSAL DE BENS",
                   "SEPARACAO TOTAL DE BENS": "SEPARAÇÃO TOTAL DE BENS",
                   "SEPARACAO CONVENCIONAL DE BENS": "SEPARAÇÃO CONVENCIONAL DE BENS",
                   "SEPARACAO OBRIGATORIA DE BENS": "SEPARAÇÃO OBRIGATÓRIA DE BENS",
                   "SEPARACAO LEGAL DE BENS": "SEPARAÇÃO LEGAL DE BENS",
                   "PARTICIPACAO FINAL NOS AQUESTOS": "PARTICIPAÇÃO FINAL NOS AQUESTOS"}


def limpar(campo: dict, texto: str) -> str:
    texto = texto.replace("_", " ").replace("ª", "º")
    texto = re.sub(r"\s+", " ", texto).strip()
    tipo = campo.get("data_type", "text")
    fid = campo["field_id"]
    if fid == "regime_bens":
        return _regime_mais_parecido(texto)
    if tipo in NUMERIC_TYPES:
        return re.sub(r"\D", "", texto.translate(DIGIT_FIX))
    if _eh_cpf(fid):
        d = re.sub(r"\D", "", texto.translate(DIGIT_FIX))
        return f"{d[:3]}.{d[3:6]}.{d[6:9]}-{d[9:]}" if len(d) == 11 else texto
    if fid == "matricula":
        d = re.sub(r"\D", "", texto.translate(DIGIT_FIX))
        if len(d) == 32:
            return f"{d[:6]}.{d[6:8]}.{d[8:10]}.{d[10:14]}.{d[14]}.{d[14 + 1:20]}.{d[20:23]}.{d[23:30]}-{d[30:]}"
        return texto
    if fid == "numero_dnv":  # 11 algarismos -> 00-00000000-0; outra quantidade fica como lida (a regra aponta)
        d = re.sub(r"\D", "", texto.translate(DIGIT_FIX))
        return f"{d[:2]}-{d[2:10]}-{d[10:]}" if len(d) == 11 else texto
    if fid.startswith("horario_"):
        d = re.sub(r"\D", "", texto.translate(DIGIT_FIX))
        if len(d) == 5 and ":" not in texto:  # os dois-pontos lidos como algarismo: "15217" -> "15:17"
            d = d[:2] + d[3:]
        return f"{d[:2]}:{d[2:4]}" if len(d) == 4 else texto
    if tipo == "uf":
        letras = re.sub(r"[^A-Z0-9]", "", _sem_acento(texto).upper())
        letras = letras.replace("0", "O").replace("5", "S").replace("8", "B").replace("1", "I")
        return _uf_mais_parecida(letras)
    if fid in {"oficial_cidade_uf", "data_emissao", "oficial_endereco"}:
        # "Curitiba 7 PR" / "Curitiba PR" -> "Curitiba - PR" (o traço fino some ou vira dígito)
        fim = "$" if fid == "oficial_endereco" else r"(?=\s|$)"
        texto = re.sub(r"([a-zà-ú])\s*(?:\s[\d\-–~=:;.,']\s*|\s)([A-Z]{2})\b\s*[,.;1]?" + fim,
                       lambda m: (f"{m.group(1)} - {m.group(2)}" + ("," if fid == "data_emissao" else ""))
                       if m.group(2) in UF_VALUES else m.group(0), texto, count=1)
        texto = re.sub(r"\bn\s+(?=\d)", "nº ", texto) if fid == "oficial_endereco" else texto
        texto = re.sub(r"\bn\s*['\"?º°o]\s*(?=\d)", "nº ", texto)  # n' 277 -> nº 277
        if fid == "oficial_endereco":
            texto = texto.replace(";", ",")  # endereço não usa ponto e vírgula
        texto = re.sub(r"\s+([,;])", r"\1", texto)
        texto = re.sub(r",(?=\S)", ", ", texto).strip(" ,")
    if fid == "existencia_filhos":
        texto = re.sub(r"(?<=\d) (?=\d)", "", texto)
        texto = re.sub(r"\s+([,;])", r"\1", texto)
    if tipo == "date":  # "28 de novembro de 2024"
        texto = re.sub(r"(?<=\d) (?=\d)", "", texto)  # "2 7" -> "27" (letra com espaço largo)
        texto = re.sub(r"(\d)\s*de\s*", r"\1 de ", texto)
        texto = re.sub(r"\s*de\s*(\d)", r" de \1", texto)
        return re.sub(r"\s+", " ", texto).strip()
    return texto


# "auto" = escolhe sozinho: PDF digital limpo -> método da versão 1 (comprovado);
#          escaneado/com tons -> alinha a página e normaliza o tom antes (versão 2).
METODO_PADRAO = "auto"


def ler_documento(pdf: Path, modelo: Modelo, metodo: str = METODO_PADRAO) -> dict[str, dict]:
    return ler_imagem(renderizar(pdf, modelo.dpi), modelo, metodo)


def preparar_imagem(doc: np.ndarray, modelo: Modelo, metodo: str = METODO_PADRAO) -> tuple[np.ndarray, np.ndarray, dict]:
    """Devolve (página alinhada, imagem só com a tinta, info do alinhamento)."""
    base = _template_image(str(modelo.template), modelo.dpi)
    if metodo == "auto":
        metodo = "v1" if eh_pdf_digital(doc, base) else "v2"
    if metodo == "v1":
        return doc, _tinta(doc, base), {"alinhado": False, "metodo": "v1", "escaneado": False}
    alinhada, info = alinhar(doc, base)
    info |= {"metodo": "v2", "escaneado": True}
    return alinhada, tinta_normalizada(alinhada, _escuridao_modelo(str(modelo.template), modelo.dpi)), info


def ler_imagem(doc: np.ndarray, modelo: Modelo, metodo: str = METODO_PADRAO) -> dict[str, dict]:
    _, tinta, _ = preparar_imagem(doc, modelo, metodo)
    return ler_tinta(tinta, modelo)


def ler_tinta(tinta: np.ndarray, modelo: Modelo) -> dict[str, dict]:
    campos, recortes = {}, {}
    for campo in modelo.mapping["fields"]:
        fid = campo["field_id"]
        if fid in SKIP_FIELDS:
            continue
        recorte = _preparar_recorte(tinta, campo["bbox"])
        if recorte is None:
            campos[fid] = {"texto": "", "bruto": "", "confianca": 1.0, "vazio": True}
            continue
        numerico = campo.get("data_type") in NUMERIC_TYPES or (_eh_cpf(fid) or fid in {"matricula", "crm_uf", "numero_dnv"} or fid.startswith("horario_"))
        bruto, conf = _ler(recorte, numerico)
        texto = limpar(campo, bruto)
        if campo.get("data_type") == "integer" and not _numero_plausivel(campo, texto):
            bruto, conf, texto = _reler_numero(tinta, campo, bruto, conf, texto)
        campos[fid] = {"texto": texto, "bruto": bruto, "confianca": round(conf, 3), "vazio": False}
        recortes[fid] = (campo, recorte)
    _segunda_leitura_manuscrito(campos, recortes)
    return campos


# --- letra à mão: o TrOCR treinado (poc/manuscrito.py) relê os campos em que o EasyOCR ficou em dúvida ---
LIMIAR_MANUSCRITO = 0.9  # texto digitado sai quase sempre acima disto; letra à mão quase sempre abaixo
LIMIAR_DOC_MANUSCRITO = 0.83  # confiança média do EasyOCR: digitadas >= 0.86, manuscritas <= 0.80
_FORMATOS = {"matricula": lambda d: len(d) == 32, "cpf": lambda d: len(d) == 11,
             "numero_dnv": lambda d: len(d) in (11, 12)}


def _confere(fid: str, d: str) -> bool:
    """Número com dígito verificador que confere (CPF e matrícula)."""
    from poc.regras import cpf_valido
    from poc.regras import matricula_check_digits
    if _eh_cpf(fid):
        return cpf_valido(d)
    if fid == "matricula":
        return len(d) == 32 and matricula_check_digits(d[:30]) == d[30:]
    return False



def _reparar_1_7(fid: str, leituras: list[str], campos: dict) -> str | None:
    """Letra à mão confunde 1 e 7. Se nenhuma leitura tem o dígito verificador certo, tenta trocar UM 1<->7
    (na matrícula, o ano também tem de ser o do registro). Só aceita se houver exatamente uma solução."""
    ano = campos.get("ano_registro", {}).get("texto", "")
    if not ano and campos.get("data_registro_extenso", {}).get("texto"):  # nascimento: só há a data por extenso
        from poc.regras import _data_extenso
        partes = _data_extenso(campos["data_registro_extenso"]["texto"])
        ano = str(partes[2]) if partes else ""
    solucoes = set()
    for t in leituras:
        if fid == "matricula" and len(re.sub(r"\D", "", t)) == 32 and len(ano) == 4 and ano.isdigit():
            pos = [i for i, ch in enumerate(t) if ch.isdigit()][10:14]  # dígitos do ano dentro da matrícula
            ano_lido = "".join(t[i] for i in pos)
            if ano_lido != ano and all(a == b or {a, b} == {"1", "7"} for a, b in zip(ano_lido, ano)):
                t = list(t)
                for i, ch in zip(pos, ano):
                    t[i] = ch
                t = "".join(t)
        if _confere(fid, re.sub(r"\D", "", t)):
            solucoes.add(t)
            continue
        digitos = [i for i, ch in enumerate(t) if ch.isdigit()]
        # na matrícula não se mexe nas partes fixas: acervo (01), serviço (55), ano e tipo de livro
        fixos = {digitos[k] for k in (6, 7, 8, 9, 10, 11, 12, 13, 14) if k < len(digitos)} if fid == "matricula" else set()
        for i, ch in enumerate(t):
            if ch in "17" and i not in fixos:
                c = t[:i] + ("7" if ch == "1" else "1") + t[i + 1:]
                if _confere(fid, re.sub(r"\D", "", c)):
                    solucoes.add(c)
    return solucoes.pop() if len(solucoes) == 1 else None

def _manuscrito_disponivel() -> bool:
    import os
    from poc.manuscrito import MODELO_AJUSTADO
    return os.environ.get("POC_MANUSCRITO", "1") != "0" and (MODELO_AJUSTADO / "model.safetensors").exists()


def _segunda_leitura_manuscrito(campos: dict, recortes: dict) -> None:
    confs = [campos[f]["confianca"] for f in recortes]
    manuscrito = bool(confs) and sum(confs) / len(confs) < LIMIAR_DOC_MANUSCRITO
    # certidão manuscrita: o TrOCR relê tudo (o EasyOCR erra com muita certeza: 2014 -> 2074, GO -> 6O)
    duvidosos = [fid for fid in recortes if manuscrito or campos[fid]["confianca"] < LIMIAR_MANUSCRITO]
    if not duvidosos or not _manuscrito_disponivel():
        return
    from poc.manuscrito import ler_linhas
    lidos = []
    for i in range(0, len(duvidosos), 16):
        lidos += ler_linhas([recortes[f][1] for f in duvidosos[i:i + 16]])
    for fid, (bruto, conf) in zip(duvidosos, lidos):
        campo = recortes[fid][0]
        texto = limpar(campo, bruto)
        atual = campos[fid]
        formato = _FORMATOS.get("cpf" if _eh_cpf(fid) else fid)
        if formato:  # números longos: dígito verificador decide; senão fica a leitura com o formato certo
            d_atual, d_novo = re.sub(r"\D", "", atual["texto"]), re.sub(r"\D", "", texto)
            if (_eh_cpf(fid) or fid == "matricula") and manuscrito and not _confere(fid, d_atual) and not _confere(fid, d_novo):
                reparo = _reparar_1_7(fid, [atual["texto"], texto], campos)
                if reparo:
                    campos[fid] = atual | {"texto": reparo, "leitor": "manuscrito", "reparado": True}
                continue
            if _confere(fid, d_atual) != _confere(fid, d_novo):
                if _confere(fid, d_atual):
                    continue
            elif formato(d_atual) or not formato(d_novo):
                continue
        elif campo.get("data_type") == "integer" and _numero_plausivel(campo, atual["texto"]) \
                and not _numero_plausivel(campo, texto):
            continue
        elif texto != atual["texto"] and atual["confianca"] >= conf + 0.2:
            continue  # o EasyOCR tem muito mais certeza do que o TrOCR (ex.: 1962 lido 1982 pelo TrOCR com dúvida)
        campos[fid] = {"texto": texto, "bruto": bruto, "confianca": round(conf, 3), "vazio": False,
                       "leitor": "manuscrito"}


def _numero_plausivel(campo: dict, texto: str) -> bool:
    """O número lido cabe nos limites do campo (dia 1-31, mês 1-12, ano 1900-2100...)?"""
    if not texto.isdigit():
        return False
    if campo["field_id"].startswith(("dia_", "mes_")) and len(texto) != 2:  # certidões usam 2 algarismos (05, 11)
        return False
    regra = campo.get("validation") or {}
    minimo, maximo = regra.get("min_value"), regra.get("max_value")
    return (minimo is None or int(texto) >= minimo) and (maximo is None or int(texto) <= maximo)


def _reler_numero(tinta: np.ndarray, campo: dict, bruto: str, conf: float, texto: str) -> tuple[str, float, str]:
    """Segunda opinião para campos numéricos curtos cuja leitura saiu vazia ou impossível.

    Lê de novo o mesmo recorte de outras formas (mais ampliado, com o traço engrossado,
    e lendo a caixa inteira de uma vez) e fica com o valor plausível mais votado. Se
    nenhuma releitura for plausível, mantém a leitura original (a regra vai apontá-la).
    """
    x1, y1, x2, y2 = campo["bbox"]
    h, w = tinta.shape
    crop = tinta[max(0, y1 - 6):min(h, y2 + 10), max(0, x1 - 4):min(w, x2 + 4)]
    crop = cv2.copyMakeBorder(crop, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    grosso = cv2.erode(crop, np.ones((2, 2), np.uint8))
    variantes = [cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
                 for img in (crop, grosso) for f in (1.5, 2.5)]
    votos: dict[str, list[float]] = {}
    for img in variantes:
        lido, c = _ler(img, True)
        try:  # lê a caixa inteira como um único texto (não depende de achar as letras primeiro)
            inteiro = _reader().recognize(img, allowlist="0123456789", detail=1)
        except Exception:
            inteiro = []
        for b, cc in [(lido, c)] + [(item[1], float(item[2])) for item in inteiro]:
            t = limpar(campo, b)
            if _numero_plausivel(campo, t):
                votos.setdefault(t, []).append(cc)
    if not votos:
        return bruto, conf, texto
    melhor = max(votos, key=lambda t: (len(votos[t]), sum(votos[t])))
    return melhor, float(max(votos[melhor])), melhor


def identificar_tipo(pdf: Path) -> dict:
    """Lê o título do documento (faixa do topo) para saber que tipo de certidão é."""
    img = renderizar(pdf, 150)
    topo = cv2.cvtColor(img[: img.shape[0] // 5], cv2.COLOR_BGR2GRAY)
    linhas = _reader().readtext(topo, detail=0)
    texto = _sem_acento(" ".join(linhas)).upper()
    if "OBITO" in texto or "NATIMORTO" in texto:
        tipo = "certidao_obito"
    elif "NASCIMENTO" in texto:
        tipo = "certidao_nascimento"
    elif "CASAMENTO" in texto:
        tipo = "certidao_casamento"
    else:
        tipo = "desconhecido"
    # modelo nacional (ON-RCPN) x modelo sintético: o sintético encaixa no seu modelo em branco (semelhança ~0,85-0,90);
    # o nacional, com outro desenho, fica abaixo de 0,4
    semelhanca = semelhanca_modelo_sintetico(pdf)
    return {"tipo": tipo, "titulo_lido": " ".join(linhas), "nacional": semelhanca < 0.6, "semelhanca_modelo": semelhanca}


def semelhanca_modelo_sintetico(pdf: Path) -> float:
    """Maior semelhança (0 a 1, após alinhar) entre a página e os modelos em branco das certidões sintéticas."""
    from poc.documentos import TIPOS
    img = renderizar(pdf, 40)
    melhor = 0.0
    for t in TIPOS.values():
        if not (t.pasta / "template.pdf").exists():
            continue
        base = _template_image(str(t.pasta / "template.pdf"), 40)
        h, w = base.shape[:2]
        a = cv2.GaussianBlur(cv2.cvtColor(base, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
        b = cv2.GaussianBlur(cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (w, h), interpolation=cv2.INTER_AREA),
                             (5, 5), 0).astype(np.float32)
        try:
            cc, _ = cv2.findTransformECC(a, b, np.eye(2, 3, dtype=np.float32), cv2.MOTION_EUCLIDEAN,
                                         (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-5), None, 5)
        except cv2.error:
            cc = 0.0
        melhor = max(melhor, float(cc))
    return round(melhor, 3)
