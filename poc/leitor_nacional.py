"""Leitura por OCR de certidões do modelo nacional (ON-RCPN) digitalizadas, ou seja, sem texto digital.

Passos:
1. Converte cada página em imagem e endireita a folha (procura o ângulo em que as linhas ficam retas).
2. Lê a página inteira com EasyOCR (cada pedaço de texto com a sua posição).
3. Reconhece os rótulos do formulário ("Matrícula", "Dia", "UF"...) mesmo com pequenos erros de leitura.
4. Usa a mesma ligação rótulo -> valor das certidões eletrônicas (poc/leitor_digital.montar_valores).
5. Limpa os valores conforme o campo (algarismos, CPF, UF, horário).
"""
from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import cv2
import fitz
from functools import lru_cache
import numpy as np

from poc.leitor import DIGIT_FIX, UF_VALUES, _reader
from poc.leitor_digital import ROTULOS, montar_valores
from poc.leitor_foto import A4, achar_folha, aplanar, eh_foto, uniformizar_luz

DPI = 220
QUALIDADE_MINIMA = 0.35  # abaixo disto a leitura não é confiável: pedir nova foto/digitalização
DPI_FOTO = 300  # foto desentortada em resolução maior: os rótulos pequenos ficam mais legíveis
# rótulos que existem no formulário mas não têm campo próprio (precisam ser reconhecidos como rótulo)
EXTRAS = {"certidao_casamento": ["NOME ATUAL DOS CÔNJUGES:", "NÚMERO DO CPF", "1º Cônjuge:", "2º Cônjuge:",
                                 "Data de nascimento"]}
# valores de lista fechada: o OCR troca uma letra e a regra reprovaria por "não reconhecido"
_OPCOES = {
    "regime_bens": ["Comunhão parcial de bens", "Comunhão universal de bens", "Separação total de bens",
                    "Separação convencional de bens", "Separação obrigatória de bens", "Separação legal de bens",
                    "Participação final nos aquestos"],
    "estado_civil": ["Solteiro", "Solteira", "Casado", "Casada", "Divorciado", "Divorciada", "Viúvo", "Viúva",
                     "Separado judicialmente", "Separada judicialmente"],
    "sexo": ["masculino", "feminino", "ignorado"],
}
CAMPOS_DATA = re.compile(r"(^|_)(dia|mes|ano)(_|$)")
LAYOUTS = Path(__file__).resolve().parent / "dados" / "layouts_nacionais.json"


def gerar_layouts(pastas: dict[str, str]) -> None:
    """Posição de cada rótulo do formulário (só rótulos, sem dados pessoais), tirada das certidões eletrônicas.

    x é fixo; y é a menor distância ao rótulo "Matrícula" vista (valores de 2 linhas empurram o resto para baixo).
    """
    import json
    from poc.leitor_digital import _spans
    saida = {}
    for tipo, pasta in pastas.items():
        mapa = ROTULOS[tipo]
        menor: dict = {}
        ref_y = None
        for pdf in sorted(Path(pasta).glob("*.pdf"))[::2]:
            with fitz.open(pdf) as d:
                sp = _spans(d[0])
            fim = next((x["bbox"][1] for x in sp if x["texto"].startswith("CNS N") or x["texto"] == "VIDE VERSO"), 9999)
            rot = sorted((x for x in sp if x["rotulo"] and x["bbox"][1] < fim), key=lambda x: (round(x["bbox"][1]), x["bbox"][0]))
            y0 = next(x["bbox"][1] for x in rot if x["texto"] == "Matrícula")
            ref_y = y0 if ref_y is None else min(ref_y, y0)
            cont: dict = {}
            for x in rot:
                k = (x["texto"], cont.get(x["texto"], 0))
                cont[x["texto"]] = k[1] + 1
                b = x["bbox"]
                if k not in menor or b[1] - y0 < menor[k][1]:
                    menor[k] = (b[0], b[1] - y0, b[2] - b[0], b[3] - b[1])
        saida[tipo] = [{"texto": t, "n": n, "campo": mapa.get((t, n)),
                        "bbox": [round(x, 1), round(ref_y + dy, 1), round(x + w, 1), round(ref_y + dy + h, 1)]}
                       for (t, n), (x, dy, w, h) in sorted(menor.items(), key=lambda i: (i[1][1], i[1][0]))]
    LAYOUTS.write_text(json.dumps(saida, ensure_ascii=False, indent=1), encoding="utf-8")


def _layout(tipo: str) -> list[dict]:
    import json
    if not LAYOUTS.exists():
        return []
    return json.loads(LAYOUTS.read_text(encoding="utf-8")).get(tipo, [])


def _completar_rotulos(pedacos: list[dict], tipo: str) -> list[dict]:
    """Usa a posição fixa dos rótulos: liga cada rótulo lido ao seu lugar no formulário, repõe os que o OCR
    não leu (marca d'água por cima) e descarta pedaços de rótulo estragados que pareceriam valores."""
    layout = _layout(tipo)
    lidos = [p for p in pedacos if p["rotulo"]]
    if not layout or not lidos:
        return pedacos
    unicos = {e["texto"] for e in layout if sum(x["texto"] == e["texto"] for x in layout) == 1}
    pares = []
    for e in layout:
        achados = [p for p in lidos if p["texto"] == e["texto"]]
        if e["texto"] in unicos and len(achados) == 1:
            pares.append((achados[0]["bbox"][0] - e["bbox"][0], achados[0]["bbox"][1] - e["bbox"][1]))
    if not pares:
        return pedacos
    dx = float(np.median([p[0] for p in pares]))
    dy_global = float(np.median([p[1] for p in pares]))

    def e_unico(p, i, dy):
        e = layout[i]
        desce = p["bbox"][1] - (e["bbox"][1] + dy)
        return e["texto"] in unicos and len(e["texto"]) >= 6 and 0 < desce <= 90 and abs(p["bbox"][0] - (e["bbox"][0] + dx)) < 12

    # 1. cada rótulo lido -> entrada do formulário com o mesmo texto mais perto (de cima para baixo, o desvio vai crescendo)
    usados: dict[int, dict] = {}
    dy = dy_global
    for p in sorted(lidos, key=lambda p: p["bbox"][1]):
        cand = [(abs(p["bbox"][1] - (e["bbox"][1] + dy)) + abs(p["bbox"][0] - (e["bbox"][0] + dx)), i)
                for i, e in enumerate(layout) if e["texto"] == p["texto"] and i not in usados]
        dist, i = min(cand, default=(99, None))
        if i is not None and dist > 18 and e_unico(p, i, dy):
            dist = 0  # valor de várias linhas acima empurrou a folha para baixo: rótulo único continua sendo ele
        if i is None or dist > 18:
            linha_de_rotulos = any(abs(p["bbox"][1] - (e["bbox"][1] + dy)) < 3 for e in layout)
            if linha_de_rotulos:
                p["campo"] = None  # pedaço de rótulo repetido/estragado: não conta
            else:  # não está no lugar de nenhum rótulo: é um valor (ex.: genitor chamado "NOME")
                p["rotulo"], p["texto"] = False, p.get("texto_ocr", p["texto"])
            continue
        usados[i] = p
        p["campo"] = layout[i]["campo"]
        dy = p["bbox"][1] - layout[i]["bbox"][1]

    # 2. repõe os rótulos que faltam, com o desvio dos vizinhos já encontrados
    def desvio(e):
        mesma_linha = [usados[i] for i, x in enumerate(layout) if i in usados and abs(x["bbox"][1] - e["bbox"][1]) < 2]
        if mesma_linha:
            return mesma_linha[0]["bbox"][1] - layout[[i for i in usados if usados[i] is mesma_linha[0]][0]]["bbox"][1]
        acima = [(layout[i]["bbox"][1], usados[i]["bbox"][1] - layout[i]["bbox"][1]) for i in usados if layout[i]["bbox"][1] < e["bbox"][1]]
        if acima:
            return max(acima)[1]
        abaixo = [(layout[i]["bbox"][1], usados[i]["bbox"][1] - layout[i]["bbox"][1]) for i in usados]
        return min(abaixo)[1] if abaixo else dy_global
    valores_lidos = [p for p in pedacos if not p["rotulo"]]
    def empurrar(caixa, limite):
        """Rótulo reposto em cima de uma linha de valor: a folha cresceu (valor de várias linhas acima).
        Desce o rótulo para logo acima do primeiro valor da sua coluna."""
        alt = caixa[3] - caixa[1]
        cobre = [p for p in valores_lidos if p["bbox"][3] - p["bbox"][1] > alt + 1.5
                 and min(p["bbox"][3], caixa[3]) - max(p["bbox"][1], caixa[1]) > 0.5 * alt]
        if not cobre:
            return caixa
        coluna = [p["bbox"][1] for p in valores_lidos if abs(p["bbox"][0] - caixa[0]) < 15
                  and caixa[1] < p["bbox"][1] < limite]
        if not coluna:
            return caixa
        primeiro = min(coluna)
        # logo abaixo da última linha que começou antes do primeiro valor da coluna (fica com o campo de cima)
        topo = max([p["bbox"][3] for p in valores_lidos if caixa[1] - alt < p["bbox"][1] < primeiro] + [primeiro - alt - 1])
        return (caixa[0], topo, caixa[2], topo + alt) if topo > caixa[1] else caixa
    novos = []
    for i, e in enumerate(layout):
        if i in usados:
            continue
        d = desvio(e)
        b = e["bbox"]
        abaixo = [usados[j]["bbox"][1] for j in usados if layout[j]["bbox"][1] > b[1] + 2]
        caixa = (b[0] + dx, b[1] + d, b[2] + dx, b[3] + d)
        if not any(abs(layout[j]["bbox"][1] - b[1]) < 2 for j in usados):  # sem vizinho lido na mesma linha
            caixa = empurrar(caixa, min(abaixo, default=9999))
        novos.append({"texto": e["texto"], "bbox": caixa, "rotulo": True,
                      "campo": e["campo"], "confianca": 0.0, "sintetico": True})

    # 3. pedaços que caem em cima de um rótulo são restos do rótulo, não valores
    lidos = [p for p in lidos if p["rotulo"]]
    rotulos = lidos + novos
    def dentro_de_rotulo(p):
        b = p["bbox"]
        area = max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)
        for r in rotulos:
            rb = r["bbox"]
            sx = min(b[2], rb[2] + 2) - max(b[0], rb[0] - 2)
            sy = min(b[3], rb[3] + 1) - max(b[1], rb[1] - 1)
            if sx > 0 and sy > 0 and sx * sy > 0.5 * area:
                return True
            # rótulo lido tão mal que não foi reconhecido, mas está no lugar dele (mesma altura, cobre a caixa)
            area_r = max((rb[2] - rb[0]) * (rb[3] - rb[1]), 1e-6)
            if sx > 0 and sy > 0 and sx * sy > 0.5 * area_r and abs((b[1] + b[3]) - (rb[1] + rb[3])) / 2 < 3:
                return True
        return False
    nomes = [_norm(e["texto"]) for e in layout]
    def parece_rotulo(p):  # pedaço quase ilegível que lembra um rótulo (ex.: "-Nissomo CPF_")
        return p["confianca"] < 0.3 and max(_parecido(_norm(p["texto"]), n) for n in nomes) >= 0.5
    return [p for p in pedacos if p["rotulo"] or not (dentro_de_rotulo(p) or parece_rotulo(p))] + novos




def _separar_colunas(pedacos: list[dict]) -> list[dict]:
    """O OCR às vezes junta valores de caixas vizinhas num só pedaço ("Brasileira Viúva", "Santana AP").
    Se o pedaço atravessa o início de outra coluna (rótulo logo acima), corta-o no espaço mais próximo."""
    rotulos = [p for p in pedacos if p["rotulo"] and p.get("campo")]
    saida = []
    for p in pedacos:
        if p["rotulo"] or " " not in p["texto"]:
            saida.append(p)
            continue
        x0, y0, x1, y1 = p["bbox"]
        cortes = sorted({r["bbox"][0] for r in rotulos if 0 < y0 - r["bbox"][1] <= 14 and x0 + 8 < r["bbox"][0] < x1 - 5})
        if not cortes:
            saida.append(p)
            continue
        texto, largura = p["texto"], x1 - x0
        espacos = [i for i, c in enumerate(texto) if c == " "]
        inicio, ini_x = 0, x0
        for cx in cortes:
            alvo = (cx - x0) / largura * len(texto)
            i = min(espacos, key=lambda e: abs(e - alvo), default=None)
            if i is None or i <= inicio or abs(i - alvo) > 4:
                continue
            fim_x = x0 + largura * i / len(texto)
            saida.append(p | {"texto": texto[inicio:i].strip(), "bbox": (ini_x, y0, fim_x, y1)})
            inicio, ini_x = i + 1, cx
        saida.append(p | {"texto": texto[inicio:].strip(), "bbox": (ini_x, y0, x1, y1)})
    return [p for p in saida if p["texto"]]


def _norm(texto: str) -> str:
    sem = "".join(c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn")
    return re.sub(r"[^A-Z0-9]", "", sem.upper())


def _parecido(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def _imagem(pagina, dpi: int, clip=None) -> np.ndarray:
    pix = pagina.get_pixmap(dpi=dpi, alpha=False, clip=clip)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if pix.n >= 3 else img[:, :, 0].copy()


def angulo_inclinacao(cinza: np.ndarray) -> float:
    """Ângulo (graus) que deixa as linhas de texto e as molduras mais retas (perfil horizontal mais "pontudo")."""
    pequeno = cv2.resize(cinza, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    tinta = (cv2.adaptiveThreshold(pequeno, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15) > 0).astype(np.float32)
    h, w = tinta.shape
    melhor, melhor_nota = 0.0, -1.0
    for passo, centro, alcance in ((0.2, 0.0, 3.0), (0.04, None, 0.2)):
        c = melhor if centro is None else centro
        for ang in np.arange(c - alcance, c + alcance + 1e-9, passo):
            m = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
            linhas = cv2.warpAffine(tinta, m, (w, h)).sum(axis=1)
            nota = float(np.var(linhas))
            if nota > melhor_nota:
                melhor, melhor_nota = float(ang), nota
    return melhor


def endireitar(cinza: np.ndarray) -> tuple[np.ndarray, float]:
    ang = angulo_inclinacao(cinza)
    if abs(ang) < 0.05:
        return cinza, 0.0
    h, w = cinza.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    return cv2.warpAffine(cinza, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), ang


def sem_molduras(cinza: np.ndarray, escala: float) -> np.ndarray:
    """Apaga as linhas das caixas (horizontais e verticais compridas), que o OCR confunde com "1" ou "|"."""
    tinta = cv2.adaptiveThreshold(cinza, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 8)
    ret = lambda w, h: cv2.getStructuringElement(cv2.MORPH_RECT, (w, h))
    comp_h, comp_v, grosso = int(10 * escala), int(14 * escala), 5
    # só linhas finas: some na abertura fina e não sobrevive à abertura grossa (traços de letra são grossos)
    horiz = cv2.subtract(cv2.morphologyEx(tinta, cv2.MORPH_OPEN, ret(comp_h, 1)),
                         cv2.dilate(cv2.morphologyEx(tinta, cv2.MORPH_OPEN, ret(comp_h, grosso)), ret(3, 3)))
    vert = cv2.subtract(cv2.morphologyEx(tinta, cv2.MORPH_OPEN, ret(1, comp_v)),
                        cv2.dilate(cv2.morphologyEx(tinta, cv2.MORPH_OPEN, ret(grosso, comp_v)), ret(3, 3)))
    linhas = cv2.dilate(cv2.bitwise_or(horiz, vert), np.ones((3, 3), np.uint8))
    papel = cv2.medianBlur(cinza, 21)
    limpo = cinza.copy()
    limpo[linhas > 0] = papel[linhas > 0]
    return limpo


def _ocr(cinza: np.ndarray, escala: float, dy: float = 0.0, canvas: int = 2600) -> list[dict]:
    """Pedaços de texto com caixa em pontos do PDF. Ignora texto inclinado (marca d'água)."""
    saida = []
    for pts, texto, conf in _reader().readtext(cinza, detail=1, paragraph=False, canvas_size=canvas, mag_ratio=1.0):
        p = np.asarray(pts, dtype=np.float32)
        topo = p[1] - p[0]
        if abs(np.degrees(np.arctan2(topo[1], topo[0]))) > 8:
            continue
        x0, y0 = p.min(axis=0) / escala
        x1, y1 = p.max(axis=0) / escala
        if x1 < 70 or x0 > 530 or not re.search(r"[0-9A-Za-zÀ-ú]", texto):
            continue
        letras = len(re.sub(r"[^0-9A-Za-zÀ-ú]", "", texto))
        if (letras <= 3 and conf < 0.45 and not texto.strip().isalpha()) or (y1 - y0 > 16 and letras <= 4 and conf < 0.6):  # restos da marca d'água
            continue
        if texto.strip():
            saida.append({"texto": texto.strip(), "bbox": (float(x0), float(y0) + dy, float(x1), float(y1) + dy),
                          "confianca": float(conf)})
    return saida


def _marcar_rotulos(pedacos: list[dict], tipo: str) -> None:
    """Troca o texto de cada rótulo reconhecido pela forma oficial e marca rotulo=True."""
    oficiais = sorted({r for r, _ in ROTULOS.get(tipo, {})} | set(EXTRAS.get(tipo, [])))
    normais = [(_norm(r), r) for r in oficiais]
    for p in pedacos:
        n = _norm(p["texto"])
        p["rotulo"] = False
        if not n:
            continue
        if n.startswith("CNSN"):
            p["texto"] = "CNS Nº " + p["texto"][len(p["texto"]) - len(p["texto"].lstrip("CNSnNº°o. ")):]
            continue
        if n == "VIDEVERSO":
            p["texto"] = "VIDE VERSO"
            continue
        altura = p["bbox"][3] - p["bbox"][1]
        if altura > 12:  # rótulos são letra pequena; títulos e valores grandes não
            continue
        nota, oficial = max(((_parecido(n, nr), r) for nr, r in normais), default=(0, None))
        curto = len(_norm(oficial or "")) <= 4
        # rótulos curtos ("Dia", "UF", "CPF") só valem se forem quase iguais e com letra pequena
        if oficial and (nota >= 0.85 or (not curto and nota >= 0.72) or (curto and nota >= 0.66 and altura < 9.5)):
            if curto and altura >= 11:
                continue
            p["texto_ocr"], p["texto"], p["rotulo"] = p["texto"], oficial, True


def _linhas_texto(pedacos: list[dict]) -> str:
    """Junta os pedaços em linhas (mesma altura e perto na horizontal), para as buscas do rodapé."""
    linhas: list[list[dict]] = []
    for p in sorted(pedacos, key=lambda p: p["bbox"][1]):
        alvo = None
        for linha in linhas:
            for u in linha:
                sobrepoe = min(u["bbox"][3], p["bbox"][3]) - max(u["bbox"][1], p["bbox"][1])
                distancia = max(p["bbox"][0] - u["bbox"][2], u["bbox"][0] - p["bbox"][2])
                if sobrepoe > 0.4 * min(u["bbox"][3] - u["bbox"][1], p["bbox"][3] - p["bbox"][1]) and distancia < 25:
                    alvo = linha
                    break
            if alvo is not None:
                break
        (alvo.append(p) if alvo is not None else linhas.append([p]))
    return "\n" + "\n".join(" ".join(p["texto"] for p in sorted(linha, key=lambda p: p["bbox"][0]))
                             for linha in linhas) + "\n"


def _rodape(textos: list[str], valores: dict) -> None:
    """CNS, oficial e data de emissão, com tolerância a erros do OCR (hífen perdido, º trocado)."""
    for n, texto in enumerate(textos):
        def novo(campo, valor):
            if valor and not valores.get(campo, {}).get("texto"):
                valores[campo] = {"texto": valor, "confianca": 0.5, "bbox": None, "pagina": n}
        m = re.search(r"Assinado eletronicamente por:?\s*(.+?)\s*-?\s*\d{2}/\d{2}/\d{4}", texto)
        if m and n == len(textos) - 1:
            novo("oficial_nome", m.group(1).strip(" -"))
        m = re.search(r"CNS\s*N\S*\s*\D{0,3}(\d{6})", texto)
        novo("cns_oficio", m.group(1) if m else None)
        linhas = [l for l in texto.split("\n") if l.strip()]
        tem_cartorio = False
        for k, linha in enumerate(linhas):
            palavras = linha.split()
            if palavras and "Registro" not in linha and _parecido(_norm(palavras[-1]), "OFICIAL") >= 0.6:
                if len(palavras) >= 2:
                    novo("oficial_nome", " ".join(palavras[:-1]).strip(" -"))
                elif k > 0 and "Registro" not in linhas[k - 1] and not re.search(r"\d", linhas[k - 1]):
                    novo("oficial_nome", linhas[k - 1].strip(" -"))
            if "Registro Civil" in linha or _parecido(_norm(linha), "OFICIALDEREGISTROCIVILDASPESSOASNATURAIS") > 0.8:
                tem_cartorio = True
            m = re.search(r"([A-ZÀ-Ú][\wÀ-ú' ]*?)\s*-?\s*([A-Z]{2})\s*[,.]?\s*(\d{1,2}/\d{1,2}/\d{4})", linha)
            if m:
                novo("data_emissao", f"{m.group(1).strip()} - {m.group(2)}, {m.group(3)}")
        if tem_cartorio and not valores.get("oficial_nome", {}).get("texto"):  # o bloco do cartório está lá, o nome não foi lido
            valores["oficial_nome"] = {"texto": "", "confianca": 0.01, "bbox": None, "pagina": n}


def _limpar(campo: str, texto: str) -> str:
    t = texto.strip()
    if not t:
        return t
    if "CONSTA" in _norm(t) and len(t.split()) <= 5:  # texto longo (averbação) que só menciona "consta" fica como está
        return "Nada consta" if _norm(t).startswith("NADA") else "NÃO CONSTA"
    if CAMPOS_DATA.search(campo):
        return re.sub(r"\D", "", t.translate(DIGIT_FIX))
    if campo == "matricula":
        m = re.sub(r"[^\d ]", "", t.translate(DIGIT_FIX)).split()
        if len(m) > 9 and [len(g) for g in m[:9]] == [6, 2, 2, 4, 1, 5, 3, 7, 2]:
            m = m[:9]  # lixo do OCR depois dos 9 grupos da matrícula
        return " ".join(m)
    if campo.endswith("cpf"):
        d = re.sub(r"\D", "", t.translate(DIGIT_FIX))
        return f"{d[:3]}.{d[3:6]}.{d[6:9]}-{d[9:]}" if len(d) == 11 else t
    if re.search(r"(^|_)uf(_|$)", campo) and campo != "crm_uf":
        n = _norm(t)
        if n in ("NC", "N0", "NO", "NIC", "NLC", "N1C", "NJC", "NIG", "NG") or t.upper().startswith("N/"):
            return "N/C"
        if n in UF_VALUES:
            return n
        ultimo = _norm(t.split()[-1]) if t.split() else ""
        if ultimo in UF_VALUES:
            return ultimo
        n = n.translate(str.maketrans({"0": "O", "1": "I", "5": "S", "8": "B"}))
        if n in UF_VALUES:
            return n
        notas = sorted(((_parecido(uf, n), uf) for uf in UF_VALUES), reverse=True)
        return notas[0][1] if n and notas[0][0] >= 0.75 and notas[0][0] > notas[1][0] else t
    opcoes = _OPCOES.get(re.sub(r"^conjuge\d_", "", campo))
    if opcoes:
        nota, melhor = max((_parecido(_norm(t), _norm(o)), o) for o in opcoes)
        if nota >= 0.85:  # mantém maiúsculas/minúsculas como foram escritas
            return melhor.lower() if t.islower() else melhor.upper() if t.isupper() else melhor
    if campo.startswith("horario"):
        d = re.sub(r"\D", "", t.translate(DIGIT_FIX))
        return f"{d[:2]}:{d[2:4]}" if len(d) >= 4 else t
    if campo == "numero_dnv":
        return re.sub(r"[^\d-]", "", t.translate(DIGIT_FIX))
    if campo == "idade":
        m = re.match(r"(\S+)\s+(.*)", t)
        if m:
            return f"{re.sub(r'[^0-9]', '', m.group(1).translate(DIGIT_FIX))} {m.group(2).upper()}"
    t = re.sub(r"\s+", " ", t).strip()
    if campo.startswith("data_") and campo.endswith("_extenso"):
        t = _corrigir_extenso(t)
    if campo == "existencia_filhos":  # "tllhos", "fllhas" -> filhos/filhas
        t = re.sub(r"\b[fFtTlIi1][a-zA-Z1]{0,2}lh([oa])(s?)\b", lambda m: f"filh{m.group(1)}{m.group(2)}", t)
    if "municipio" in campo:
        t = _municipio_ibge(t)
    return re.sub(r"^[^0-9A-Za-zÀ-ú(\"]+|[^0-9A-Za-zÀ-ú).\"]+$", "", t)  # sinais soltos que o OCR põe nas pontas ("~dois", "metus_")


# campo -> (caracteres aceitos, largura da caixa em pontos, quantidade esperada de caracteres ou None)
_RELER = [(re.compile(r"(^|_)ano(_|$)"), "0123456789", 28, 4), (CAMPOS_DATA, "0123456789", 22, 2),
          (re.compile(r"(^|_)uf(_|$)"), "ABCDEFGHIJKLMNOPQRSTUVWXYZ/", 22, None),
          (re.compile(r"^numero_dnv$"), "0123456789-", 70, None), (re.compile(r"^crm_uf$"), "0123456789", 70, None),
          (re.compile(r"^idade$"), "0123456789ANOSMEDIHR ", 70, None)]


def _reler_curtos(cinza: np.ndarray, escala: float, rotulos: list[dict], valores: dict,
                  original: np.ndarray | None = None) -> None:
    """Segunda leitura só da caixa de campos curtos (dia, mês, ano, UF, DNV, idade) que ficaram vazios ou estranhos."""
    for campo, v in valores.items():  # CPF lido com pouca confiança: lê de novo só os algarismos da caixa
        if not (campo.endswith("cpf") or campo == "numero_dnv") or not v.get("bbox") or v["confianca"] >= 0.9 \
                or "CONSTA" in v["texto"]:
            continue
        b = v["bbox"]
        fonte = cinza if original is None else original  # sem tirar molduras: a limpeza apaga traços finos (6 vira 5)
        recorte = fonte[int((b[1] - 1) * escala):int((b[3] + 1) * escala), int((b[0] - 3) * escala):int((b[2] + 3) * escala)]
        if recorte.size == 0:
            continue
        # três leituras (ampliações e contraste diferentes); fica a que aparece mais vezes com 11 algarismos
        votos: dict[str, list[float]] = {}
        for fator, binaria in ((1, False), (2, False), (3, False), (2, True)):
            img = cv2.resize(recorte, None, fx=fator, fy=fator, interpolation=cv2.INTER_CUBIC) if fator > 1 else recorte
            if binaria:
                img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
            for _, texto, conf in _reader().readtext(img, detail=1, allowlist="0123456789.-"):
                d = re.sub(r"\D", "", texto)
                if len(d) == 11 or campo == "numero_dnv" and len(d) >= 6:
                    votos.setdefault(d, []).append(float(conf))
        if votos:
            d, confs = max(votos.items(), key=lambda i: (len(i[1]), sum(i[1])))
            if len(confs) >= 2:
                if re.sub(r"\D", "", v["texto"]) != d:
                    v["texto"] = _limpar(campo, d)
                v["confianca"] = round(max(v["confianca"], min(1.0, sum(confs) / len(confs))), 3)
                if len(votos) > 1:  # leituras discordam num algarismo: incerto (aviso, não erro)
                    v["confianca"] = min(v["confianca"], 0.55)
    for r in rotulos:
        campo = r.get("campo")
        regra = next((x for x in _RELER if campo and x[0].search(campo) and campo != "crm_uf" or campo == "crm_uf" and x[0].pattern == "^crm_uf$"), None)
        if not regra:
            continue
        _, permitido, largura, esperado = regra
        atual = valores.get(campo, {}).get("texto", "")
        digitos = len(re.sub(r"\D", "", atual))
        if campo == "numero_dnv":
            if atual and digitos in (11, 12):
                continue
        elif campo == "idade":
            if digitos:
                continue
        elif atual and (esperado is None or digitos in (1, esperado)):
            continue
        x0, y1 = r["bbox"][0], r["bbox"][3]
        caixa = (x0 - 5, y1 + 0.5, x0 + largura, y1 + 13)
        recorte = cinza[int(caixa[1] * escala):int(caixa[3] * escala), int(caixa[0] * escala):int(caixa[2] * escala)]
        if recorte.size == 0:
            continue
        recorte = cv2.resize(recorte, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        lido = _reader().readtext(recorte, detail=1, paragraph=False, allowlist=permitido)
        if not lido:  # nada detectado: lê a caixa inteira como uma linha
            h, w = recorte.shape[:2]
            lido = _reader().recognize(recorte, horizontal_list=[[0, w, 0, h]], free_list=[], detail=1,
                                       allowlist=permitido)
        texto = " ".join(t for _, t, c in sorted(lido, key=lambda i: i[0][0][0]) if c > 0.2).strip()
        if esperado and permitido.isdigit():
            texto = texto.replace(" ", "")
            if len(texto) > esperado:
                texto = texto[-esperado:] if esperado == 2 else texto[:esperado]
        if texto:
            valores[campo] = {"texto": _limpar(campo, texto), "confianca": round(max((c for *_, c in lido), default=0), 3),
                              "bbox": caixa, "pagina": 0}


def _impossivel(campo: str, texto: str) -> bool:
    """Valor que nenhuma certidão teria (dia 48, mês 15): quase certamente erro de leitura, não de preenchimento."""
    if re.search(r"(^|_)uf(_|$)", campo) and campo != "crm_uf":
        return bool(texto) and texto not in UF_VALUES and texto != "N/C"
    if campo.endswith("_extenso"):
        return bool(re.search(r"\s(e|de)$", texto.strip()))
    if campo == "idade":  # "DIAS" sem o número
        return bool(texto) and "CONSTA" not in texto and not re.search(r"\d", texto)
    if not texto.isdigit():
        return False
    if re.search(r"(^|_)dia(_|$)", campo):
        return int(texto) > 31 or int(texto) == 0
    if re.search(r"(^|_)mes(_|$)", campo):
        return int(texto) > 12 or int(texto) == 0
    return False


def _corrigir_extenso(texto: str) -> str:
    """'dezessote de fevereiro do um mll @ novecontos' -> palavras trocadas pelas mais parecidas do vocabulário
    de datas por extenso. Só aceita a correção se o resultado formar uma data; senão devolve o texto lido."""
    from poc.regras import _MESES_SEM_ACENTO, _UNIDADES, _chave, data_por_extenso_em_palavras
    if not texto or data_por_extenso_em_palavras(texto) is not None:
        return texto
    vocab = list(_UNIDADES) + list(_MESES_SEM_ACENTO) + ["de", "e", "mil"]
    saida = []
    for p in texto.split():
        k = _chave(p).lower().strip(".,;:")
        if k in vocab:
            saida.append(p)
        elif p in ("@", "€", "0", "o", "c", "8", "&") or k in ("0", "o", "c", "@", "€"):
            saida.append("e")
        elif k in ("do", "da", "dc", "dö"):
            saida.append("de")
        else:
            nota, melhor = max((_parecido(k, w), w) for w in vocab) if k else (0, p)
            saida.append(("março" if melhor == "marco" else melhor) if nota >= 0.65 else p)
    novo = " ".join(saida)
    if data_por_extenso_em_palavras(novo) is None:
        return texto
    _EXTENSO_CORRIGIDO.add(novo)
    return novo


_EXTENSO_CORRIGIDO: set[str] = set()  # datas por extenso em que o programa trocou palavras (leitura menos segura)


def _extenso_corrigido_diverge(campo: str, texto: str, valores: dict) -> bool:
    """Data por extenso corrigida pelo programa que não bate com a data numérica: a correção pode ter inventado
    palavras a partir de lixo do OCR ('quatro vinte e três'), por isso fica como dúvida (aviso), não erro."""
    from poc.regras import data_por_extenso_em_palavras
    m = re.fullmatch(r"data_(\w+)_extenso", campo)
    if not m or texto not in _EXTENSO_CORRIGIDO:
        return False
    d = data_por_extenso_em_palavras(texto)
    num = [re.sub(r"\D", "", valores.get(f"{p}_{m.group(1)}", {}).get("texto", "")) for p in ("dia", "mes", "ano")]
    if not d or not all(num):
        return False
    return (d.day, d.month, d.year) != tuple(int(x) for x in num)


def _extenso_cortado(campo: str, texto: str, valores: dict) -> bool:
    """Ano por extenso cortado no fim da linha pelo OCR: 'um mil e novecentos e oitenta' com o ano numérico 1988."""
    from poc.regras import data_por_extenso_em_palavras
    m = re.fullmatch(r"data_(\w+)_extenso", campo)
    d = data_por_extenso_em_palavras(texto) if m else None
    ano = re.sub(r"\D", "", valores.get(f"ano_{m.group(1)}", {}).get("texto", "")) if m else ""
    if not d or len(ano) != 4 or d.year == int(ano):
        return False
    return ano.startswith(str(d.year).rstrip("0")) and str(d.year).endswith("0")


def _confirmado(campo: str, texto: str) -> bool:
    """Leitura que confere com uma lista conhecida, logo dificilmente é erro de OCR: data por extenso em que
    todas as palavras formam uma data válida, ou município que existe na lista do IBGE."""
    from poc.regras import MUNICIPIO_UF, chave_municipio, data_por_extenso_em_palavras
    if campo.endswith("_extenso") and campo.startswith("data_"):
        return data_por_extenso_em_palavras(texto) is not None
    if "municipio" in campo:
        return chave_municipio(texto) in MUNICIPIO_UF
    return False


def _municipio_ibge(texto: str) -> str:
    """'neniu Laje do Muriae' -> 'Laje do Muriae': tira 1-2 palavras soltas do início quando o resto é município."""
    from poc.regras import MUNICIPIO_UF, chave_municipio
    if not texto or chave_municipio(texto) in MUNICIPIO_UF:
        return texto
    palavras = texto.split()
    for corte in (1, 2):
        resto = " ".join(palavras[corte:])
        if len(palavras) - corte >= 1 and len(resto) >= 4 and chave_municipio(resto) in MUNICIPIO_UF:
            return resto
    return texto


def _ilegiveis(cinza: np.ndarray, escala: float, rotulos: list[dict], valores: dict) -> None:
    """Campo vazio com tinta na caixa = escrito mas não lido. Marca confiança 0.01 (vira aviso, não erro)."""
    tinta = cv2.adaptiveThreshold(cinza, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 15)
    xs = sorted({round(r["bbox"][0]) for r in rotulos})
    for r in rotulos:
        campo = r.get("campo")
        if not campo or valores.get(campo, {}).get("texto"):
            continue
        x0, y1 = r["bbox"][0], r["bbox"][3]
        direita = min([x for x in xs if x > x0 + 5] + [x0 + 250]) - 3
        caixa = tinta[int((y1 + 3) * escala):int((y1 + 10) * escala), int((x0 - 1) * escala):int(direita * escala)]
        if caixa.size and (caixa > 0).mean() > 0.015:
            valores[campo] = {"texto": "", "confianca": 0.01, "bbox": (x0, y1, direita, y1 + 12), "pagina": 0}


def tipo_por_titulo(texto: str) -> str:
    n = _norm(texto.replace("@", "O"))
    palavras = (("OBITO", "certidao_obito"), ("NATIMORTO", "certidao_obito"),
                ("NASCIMENTO", "certidao_nascimento"), ("CASAMENTO", "certidao_casamento"))
    for palavra, chave in palavras:
        if re.search(r"CERTID\w{0,3}DE" + palavra, n):
            return chave
    # letras trocadas pelo OCR ("ÓBlT@", "CASAMFNTO"): a palavra depois de "CERTIDÃO DE" mais parecida
    m = re.search(r"CERTID\w{0,3}DE(\w{4,14})", n)
    if m:
        nota, chave = max((_parecido(m.group(1)[:len(p)], p), c) for p, c in palavras)
        if nota >= 0.6:
            return chave
    return "desconhecido"


def ler_certidao_nacional(pdf: Path, tipo: str | None = None) -> dict:
    """Mesmo formato de leitor_digital.ler_certidao_eletronica, mais "transcricao" e "inclinacao"."""
    spans_paginas, textos, inclinacoes = [], [], []
    with fitz.open(pdf) as doc:
        largura, altura = doc[0].rect.width, doc[0].rect.height
        foto = eh_foto(largura, altura)
        if foto:  # depois de recortada e desentortada, a foto vira uma página A4
            largura, altura = A4
        dpi = DPI_FOTO if foto else DPI
        escala = dpi / 72
        for n, pagina in enumerate(doc):
            if n > 1:
                break
            if foto:
                cinza = _pagina_da_foto(pagina, dpi)
                if cinza is None:
                    continue
                if n == 1:
                    cinza = cinza[: int(cinza.shape[0] * 0.3)]
                cinza, ang = endireitar(cinza)
            else:
                clip = None if n == 0 else fitz.Rect(0, 0, largura, altura * 0.3)  # 2ª página: só o rodapé do cartório
                cinza, ang = endireitar(_imagem(pagina, dpi, clip))
            inclinacoes.append(round(ang, 2))
            limpo = sem_molduras(cinza, escala)
            if n == 0:
                limpo_p1, cinza_p1 = limpo, cinza
            pedacos = _ocr(limpo, escala)
            spans_paginas.append(pedacos)
    titulo = " ".join(p["texto"] for p in spans_paginas[0] if p["bbox"][1] < altura * 0.3)
    tipo = tipo or tipo_por_titulo(titulo)
    if tipo == "desconhecido":  # título mal lido: o tipo é o formulário cujos rótulos mais aparecem na página
        import copy
        notas = {}
        for candidato in ROTULOS:
            teste = copy.deepcopy(spans_paginas[0])
            _marcar_rotulos(teste, candidato)
            notas[candidato] = len({p["texto"] for p in teste if p["rotulo"]}) / max(1, len({r for r, _ in ROTULOS[candidato]}))
        melhor = max(notas, key=notas.get)
        tipo = melhor if notas[melhor] >= 0.5 else tipo
    lidos_ocr = 0
    for n, pedacos in enumerate(spans_paginas):
        _marcar_rotulos(pedacos, tipo)
        if n == 0:
            spans_paginas[0] = pedacos = _completar_rotulos(pedacos, tipo)
            lidos_ocr = sum(1 for p in pedacos if p["rotulo"] and p.get("campo") and not p.get("sintetico"))
            pedacos = spans_paginas[0] = _separar_colunas(pedacos)
        textos.append(_linhas_texto(pedacos))
    res = montar_valores(spans_paginas, textos, tipo, largura, altura, folga=10)  # OCR: início da linha varia uns pontos
    for campo, v in res["valores"].items():  # limpeza e confiança de cada valor lido na página
        bruto = v["texto"]
        v["texto"] = _limpar(campo, bruto)
        ajustado = bool(bruto) and _norm(bruto) != _norm(v["texto"]) and "CONSTA" not in _norm(v["texto"]) \
            and campo not in _OPCOES and not campo.endswith(("cpf", "matricula", "horario_nascimento", "horario_obito"))
        dentro = [p["confianca"] for p in spans_paginas[v.get("pagina", 0)] if v["bbox"] and not p["rotulo"]
                  and p["bbox"][0] >= v["bbox"][0] - 1 and p["bbox"][2] <= v["bbox"][2] + 1
                  and p["bbox"][1] >= v["bbox"][1] - 1 and p["bbox"][3] <= v["bbox"][3] + 1]
        v["confianca"] = round(min(dentro), 3) if dentro else (0.5 if v["texto"] else 0.0)
        if ajustado:
            v["confianca"] = min(v["confianca"], 0.4)  # letra trocada pelo programa: leitura incerta
    _rodape(textos, res["valores"])
    _reler_curtos(limpo_p1, escala, [p for p in spans_paginas[0] if p["rotulo"]], res["valores"], cinza_p1)
    _ilegiveis(limpo_p1, escala, [p for p in spans_paginas[0] if p["rotulo"]], res["valores"])
    for campo, v in res["valores"].items():
        if _impossivel(campo, v["texto"]):  # valor impossível (dia 48, UF "S"): leitura incerta
            v["confianca"] = min(v["confianca"], 0.4) if v["confianca"] > 0 else 0.4
        elif _extenso_cortado(campo, v["texto"], res["valores"]) or \
                _extenso_corrigido_diverge(campo, v["texto"], res["valores"]):
            v["confianca"] = min(v["confianca"], 0.4)
        elif campo == "matricula" and len(re.sub(r"\D", "", v["texto"])) not in (0, 32):
            v["confianca"] = min(v["confianca"], 0.4)  # algarismo a mais/a menos: quase sempre leitura, não erro
        elif _confirmado(campo, v["texto"]) and v["confianca"] >= 0.1:
            v["confianca"] = max(v["confianca"], 0.7)
    res["transcricao"] = bool(re.search(r"TRANSCRI\w{0,4}DE", _norm(titulo)))
    res["inclinacao"] = inclinacoes
    res["foto"] = foto
    # qualidade: fração dos rótulos do formulário que o OCR conseguiu ler (foto tremida/desfocada -> poucos)
    total = len([e for e in _layout(tipo) if e["campo"]]) if tipo != "desconhecido" else 0
    res["qualidade"] = round(lidos_ocr / total, 2) if total else 0.0
    res["legivel"] = res["qualidade"] >= QUALIDADE_MINIMA
    res["dpi"] = dpi
    res["imagem"] = cinza_p1  # página como foi lida (endireitada; na foto, recortada e desentortada)
    res["titulo"] = titulo
    return res


def _pagina_da_foto(pagina, dpi: int) -> np.ndarray | None:
    """Foto da folha -> página A4 plana, com a luz uniformizada e a nitidez realçada (rótulos pequenos)."""
    cinza = _imagem(pagina, 300)
    cantos = achar_folha(cinza)
    if cantos is None:  # folha não encontrada: usa a foto inteira esticada para A4
        h, w = cinza.shape
        cantos = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    plana = uniformizar_luz(aplanar(cinza, cantos, dpi))
    return cv2.addWeighted(plana, 2.0, cv2.GaussianBlur(plana, (0, 0), 2), -1.0, 0)


@lru_cache(maxsize=1)
def _folhas_sinteticas() -> tuple[tuple[float, float], ...]:
    """Tamanhos de página dos modelos sintéticos de teste (digitados ou manuscritos), lidos dos template.pdf."""
    from poc.documentos import TIPOS
    tamanhos = set()
    for t in TIPOS.values():
        modelo = t.pasta / "template.pdf"
        if modelo.exists():
            with fitz.open(modelo) as doc:
                tamanhos.add((round(doc[0].rect.width, 2), round(doc[0].rect.height, 2)))
    return tuple(sorted(tamanhos))


def eh_pdf_de_foto(pdf: Path) -> bool:
    with fitz.open(pdf) as doc:
        w, h = doc[0].rect.width, doc[0].rect.height
    if any(abs(w - fw) < 1 and abs(h - fh) < 1 for fw, fh in _folhas_sinteticas()):
        return False  # certidão sintética de teste (folha um pouco mais curta que A4), não é foto
    return eh_foto(w, h)


def eh_modelo_nacional(pdf: Path) -> bool:
    """Certidão do modelo nacional (cabeçalho "REGISTRO CIVIL DAS PESSOAS NATURAIS" + "CERTIDÃO DE ...")."""
    with fitz.open(pdf) as doc:
        pagina = doc[0]
        clip = fitz.Rect(0, 0, pagina.rect.width, pagina.rect.height * 0.3)
        cinza = _imagem(pagina, 150, clip)
    texto = _norm(" ".join(_reader().readtext(cinza, detail=0)))
    return "PESSOASNATURAIS" in texto or "REGISTROCIVIL" in texto
