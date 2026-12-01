"""Leitura de certidões eletrônicas reais (modelo ON-RCPN / registrocivil.org.br).

Esses PDFs já trazem o texto digital, então não é preciso OCR: cada valor (em negrito) é ligado
ao rótulo pequeno que fica no canto da sua caixa (ex.: "Data de nascimento", "UF", "DNV").
O resultado usa os mesmos nomes de campo das regras (poc/regras.py, poc/regras_nascimento.py).
"""
from __future__ import annotations

import re
from pathlib import Path

import fitz

TAMANHO_ROTULO = 7.0  # rótulos: letra pequena, sem negrito; valores: em negrito

# (rótulo, nº da ocorrência na página) -> campo. Rótulos repetidos ("UF", "Dia") são diferenciados
# pela ordem em que aparecem (de cima para baixo, da esquerda para a direita).
ROTULOS = {
    "certidao_nascimento": {
        ("Nome", 0): "nome", ("Número do CPF", 0): "cpf", ("Matrícula", 0): "matricula",
        ("Data de nascimento", 0): "data_nascimento_extenso",
        ("Dia", 0): "dia_nascimento", ("Mês", 0): "mes_nascimento", ("Ano", 0): "ano_nascimento",
        ("Horário de nascimento", 0): "horario_nascimento",
        ("Município da naturalidade", 0): "municipio_naturalidade", ("UF", 0): "uf_naturalidade",
        ("Local de nascimento", 0): "local_nascimento",
        ("Município de nascimento", 0): "municipio_nascimento", ("UF", 1): "uf_nascimento", ("Sexo", 0): "sexo",
        ("Nome do(a) genitor(a)", 0): "genitor1_nome",
        ("Município de nascimento", 1): "genitor1_municipio", ("UF", 2): "genitor1_uf",
        ("Avô(ó)(s) respectivo(s)", 0): "avos",
        ("Data de registro", 0): "data_registro_extenso", ("DNV", 0): "numero_dnv",
        ("Anotações/Averbações", 0): "averbacoes", ("Anotações voluntárias de cadastro", 0): "anotacoes_cadastro",
    },
    "certidao_obito": {
        ("NOME", 0): "nome", ("CPF", 0): "cpf", ("Matrícula", 0): "matricula",
        ("Data do falecimento", 0): "data_obito_extenso",
        ("Dia", 0): "dia_obito", ("Mês", 0): "mes_obito", ("Ano", 0): "ano_obito",
        ("Horário do falecimento", 0): "horario_obito",
        ("Local de falecimento", 0): "local_falecimento", ("Município de falecimento", 0): "municipio_falecimento",
        ("UF", 0): "uf_falecimento",
        ("Sexo", 0): "sexo", ("Estado civil", 0): "estado_civil",
        ("Nome do último conjuge ou convivente", 0): "nome_ultimo_conjuge",
        ("Idade", 0): "idade", ("Dia", 1): "dia_nascimento", ("Mês", 1): "mes_nascimento", ("Ano", 1): "ano_nascimento",
        ("Município da naturalidade", 0): "municipio_naturalidade", ("UF", 1): "uf_naturalidade",
        ("Nome do(a)s Genitor(es)", 0): "genitores", ("Causa da morte", 0): "causa_morte",
        ("Nome do médico que atestou o óbito ou, se for o caso, das testemunhas", 0): "medico_testemunhas",
        ("Número do documento", 0): "crm_uf",
        ("Local de sepultamento / Cremação", 0): "local_sepultamento", ("Município", 0): "municipio_sepultamento",
        ("UF", 2): "uf_sepultamento",
        ("Data de registro", 0): "data_registro_extenso",
        ("Dia", 2): "dia_registro", ("Mês", 2): "mes_registro", ("Ano", 2): "ano_registro",
        ("Nome do declarante", 0): "nome_declarante", ("Existência de bens", 0): "existencia_bens",
        ("Existência de filhos", 0): "existencia_filhos",
        ("Anotações/Averbações", 0): "averbacoes", ("Anotações voluntárias de cadastro", 0): "anotacoes_cadastro",
    },
    "certidao_casamento": {
        ("Matrícula", 0): "matricula",
        ("Nome no momento da habilitação", 0): "conjuge1_nome_habilitacao",
        ("Dia", 0): "conjuge1_dia_nascimento", ("Mês", 0): "conjuge1_mes_nascimento", ("Ano", 0): "conjuge1_ano_nascimento",
        ("Nacionalidade", 0): "conjuge1_nacionalidade", ("Estado Civil", 0): "conjuge1_estado_civil",
        ("Município de nascimento", 0): "conjuge1_municipio", ("UF", 0): "conjuge1_uf",
        ("Genitor(es)", 0): "conjuge1_genitores", ("Nome que passou a utilizar", 0): "conjuge1_nome_atual_registro",
        ("Nome no momento da habilitação", 1): "conjuge2_nome_habilitacao",
        ("Dia", 1): "conjuge2_dia_nascimento", ("Mês", 1): "conjuge2_mes_nascimento", ("Ano", 1): "conjuge2_ano_nascimento",
        ("Nacionalidade", 1): "conjuge2_nacionalidade", ("Estado Civil", 1): "conjuge2_estado_civil",
        ("Município de nascimento", 1): "conjuge2_municipio", ("UF", 1): "conjuge2_uf",
        ("Genitor(es)", 1): "conjuge2_genitores", ("Nome que passou a utilizar", 1): "conjuge2_nome_atual_registro",
        ("Data da celebração do casamento ou, se for o caso de conversão da união estável, data do registro", 0): "data_celebracao_extenso",
        ("Dia", 2): "dia_celebracao", ("Mês", 2): "mes_celebracao", ("Ano", 2): "ano_celebracao",
        ("Regime de bens", 0): "regime_bens",
        ("Data de registro do casamento", 0): "data_registro_extenso",
        ("Dia", 3): "dia_registro", ("Mês", 3): "mes_registro", ("Ano", 3): "ano_registro",
        ("Anotações/Averbações", 0): "averbacoes", ("Anotações voluntárias de cadastro", 0): "anotacoes_cadastro",
    },
}
ROTULOS_NASCIMENTO = ROTULOS["certidao_nascimento"]  # nome antigo

_COMUNS = {"cpf": "Número do CPF", "matricula": "Matrícula", "averbacoes": "Anotações/Averbações",
           "anotacoes_cadastro": "Anotações voluntárias de cadastro", "cns_oficio": "CNS do cartório",
           "oficial_nome": "Oficial", "data_emissao": "Local e data de emissão"}
ROTULOS_CAMPOS = {
    "certidao_nascimento": _COMUNS | {
        "nome": "Nome", "data_nascimento_extenso": "Data de nascimento (por extenso)", "dia_nascimento": "Dia",
        "mes_nascimento": "Mês", "ano_nascimento": "Ano", "horario_nascimento": "Horário de nascimento",
        "municipio_naturalidade": "Município da naturalidade", "uf_naturalidade": "UF da naturalidade",
        "local_nascimento": "Local de nascimento", "municipio_nascimento": "Município de nascimento",
        "uf_nascimento": "UF de nascimento", "sexo": "Sexo", "genitor1_nome": "Genitor(a)",
        "genitor1_municipio": "Município de nascimento do(a) genitor(a)", "genitor1_uf": "UF do(a) genitor(a)",
        "avos": "Avós", "data_registro_extenso": "Data de registro", "numero_dnv": "DNV"},
    "certidao_obito": _COMUNS | {
        "nome": "Nome do(a) falecido(a)", "data_obito_extenso": "Data do falecimento (por extenso)",
        "dia_obito": "Dia do falecimento", "mes_obito": "Mês do falecimento", "ano_obito": "Ano do falecimento",
        "horario_obito": "Horário do falecimento", "local_falecimento": "Local de falecimento",
        "municipio_falecimento": "Município de falecimento", "uf_falecimento": "UF de falecimento", "sexo": "Sexo",
        "estado_civil": "Estado civil", "nome_ultimo_conjuge": "Último cônjuge ou convivente", "idade": "Idade",
        "dia_nascimento": "Dia do nascimento", "mes_nascimento": "Mês do nascimento",
        "ano_nascimento": "Ano do nascimento", "municipio_naturalidade": "Município da naturalidade",
        "uf_naturalidade": "UF da naturalidade", "genitores": "Genitor(es)", "causa_morte": "Causa da morte",
        "medico_testemunhas": "Médico ou testemunhas", "crm_uf": "Número do documento",
        "local_sepultamento": "Local de sepultamento / cremação", "municipio_sepultamento": "Município do sepultamento",
        "uf_sepultamento": "UF do sepultamento", "data_registro_extenso": "Data de registro (por extenso)",
        "dia_registro": "Dia do registro", "mes_registro": "Mês do registro", "ano_registro": "Ano do registro",
        "nome_declarante": "Nome do declarante", "existencia_bens": "Existência de bens",
        "existencia_filhos": "Existência de filhos"},
    "certidao_casamento": {k: t for k, t in _COMUNS.items() if k != "cpf"} | {
        "conjuge1_nome": "Nome atual do 1º cônjuge", "conjuge2_nome": "Nome atual do 2º cônjuge",
        "conjuge1_cpf": "CPF do 1º cônjuge", "conjuge2_cpf": "CPF do 2º cônjuge",
        "data_celebracao_extenso": "Data da celebração (por extenso)", "dia_celebracao": "Dia da celebração",
        "mes_celebracao": "Mês da celebração", "ano_celebracao": "Ano da celebração", "regime_bens": "Regime de bens",
        "data_registro_extenso": "Data de registro do casamento (por extenso)", "dia_registro": "Dia do registro",
        "mes_registro": "Mês do registro", "ano_registro": "Ano do registro"} | {
        f"conjuge{n}_{c}": f"{t} do {n}º cônjuge" for n in (1, 2) for c, t in (
            ("nome_habilitacao", "Nome na habilitação"), ("dia_nascimento", "Dia do nascimento"),
            ("mes_nascimento", "Mês do nascimento"), ("ano_nascimento", "Ano do nascimento"),
            ("nacionalidade", "Nacionalidade"), ("estado_civil", "Estado civil"),
            ("municipio", "Município de nascimento"), ("uf", "UF de nascimento"), ("genitores", "Genitor(es)"),
            ("nome_atual_registro", "Nome que passou a utilizar"))},
}


def tem_texto_digital(pdf: Path) -> bool:
    with fitz.open(pdf) as doc:
        return len(doc[0].get_text().strip()) > 200


def eh_certidao_eletronica(pdf: Path) -> bool:
    """Certidão eletrônica do ON-RCPN: texto digital com os rótulos do formulário nacional."""
    with fitz.open(pdf) as doc:
        texto = "".join(p.get_text() for p in doc)
    return "Matrícula" in texto and "CNS" in texto and "registrocivil" in texto.lower()


def tipo_eletronico(pdf: Path) -> str:
    with fitz.open(pdf) as doc:
        titulo = doc[0].get_text().upper()[:600]
    for palavra, chave in (("ÓBITO", "certidao_obito"), ("NATIMORTO", "certidao_obito"),
                           ("NASCIMENTO", "certidao_nascimento"), ("CASAMENTO", "certidao_casamento")):
        if "CERTIDÃO DE " + palavra in titulo:
            return chave
    return "desconhecido"


def eh_transcricao(pdf: Path) -> bool:
    with fitz.open(pdf) as doc:
        return "TRANSCRIÇÃO DE" in doc[0].get_text().upper()[:600]


def _spans(pagina) -> list[dict]:
    saida = []
    for bloco in pagina.get_text("dict")["blocks"]:
        for linha in bloco.get("lines", []):
            if abs(linha["dir"][1]) > 0.01:  # texto inclinado = marca d'água
                continue
            for s in linha["spans"]:
                if s["text"].strip():
                    saida.append({"texto": s["text"].strip(), "tam": s["size"], "bbox": tuple(s["bbox"]),
                                  "rotulo": s["size"] < TAMANHO_ROTULO and not s["flags"] & 16})
    return saida


def _juntar(a, b):
    return b if a is None else (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def ler_certidao_eletronica(pdf: Path, tipo: str | None = None) -> dict:
    """Devolve {"valores": {campo: {"texto", "confianca", "bbox", "pagina"}}, "tipo", "tamanho"}.

    bbox em pontos do PDF, na página indicada (o formulário fica na 1ª; o rodapé pode ir para a 2ª).
    """
    tipo = tipo or tipo_eletronico(pdf)
    with fitz.open(pdf) as doc:
        pagina = doc[0]
        textos = [p.get_text() for p in doc]
        spans_paginas = [_spans(p) for p in doc]
        largura, altura = pagina.rect.width, pagina.rect.height
    return montar_valores(spans_paginas, textos, tipo, largura, altura)


def montar_valores(spans_paginas: list[list[dict]], textos: list[str], tipo: str, largura: float, altura: float,
                   folga: float = 4) -> dict:
    """Liga cada valor ao rótulo da sua caixa. Serve tanto para o texto digital como para o texto lido por OCR.

    spans: [{"texto", "bbox" (em pontos do PDF), "rotulo" (True = rótulo pequeno)}] por página.
    """
    mapa = ROTULOS.get(tipo, {})
    spans = spans_paginas[0]
    fim_formulario = next((s["bbox"][1] for s in spans if s["texto"].startswith("CNS N")), altura)
    fim_formulario = min(fim_formulario, next((s["bbox"][1] for s in spans if s["texto"] == "VIDE VERSO"), altura))
    rotulos = sorted((s for s in spans if s["rotulo"] and s["bbox"][1] < fim_formulario),
                     key=lambda s: (round(s["bbox"][1]), s["bbox"][0]))
    contagem: dict[str, int] = {}
    caixas = []  # (campo, bbox do rótulo)
    for r in rotulos:
        n = contagem.get(r["texto"], 0)
        contagem[r["texto"]] = n + 1
        campo = r["campo"] if "campo" in r else mapa.get((r["texto"], n))  # OCR: já ligado pela posição
        if campo:
            caixas.append((campo, r["bbox"]))
    valores: dict[str, dict] = {campo: {"texto": "", "confianca": 1.0, "bbox": None, "pagina": 0} for campo, _ in caixas}
    ultimos: dict[str, tuple] = {}  # campo -> bbox do último pedaço (valores que continuam na linha de baixo)
    for s in sorted((s for s in spans if not s["rotulo"] and s["bbox"][1] < fim_formulario),
                    key=lambda s: (round(s["bbox"][1]), s["bbox"][0])):
        x, y = s["bbox"][0], s["bbox"][1]
        # valor logo abaixo do rótulo; aceita pequena sobreposição (no OCR, valores grandes encostam no rótulo)
        acima = [c for c in caixas if 0 < y - c[1][1] <= 14
                 or (-4 < y - c[1][1] <= 0 and s["bbox"][3] > c[1][3] + 6 and x < c[1][2] and s["bbox"][2] > c[1][0])]
        alvo = None
        if acima:
            mesma_linha = [c for c in acima if c[1][0] <= x + 4]
            if mesma_linha:
                alvo = max(mesma_linha, key=lambda c: c[1][0])[0]
            else:  # valores centralizados (nome, CPF, matrícula): o rótulo mais próximo do centro
                alvo = min(acima, key=lambda c: abs((c[1][0] + c[1][2]) / 2 - (s["bbox"][0] + s["bbox"][2]) / 2))[0]
        else:  # segunda linha do mesmo valor (ex.: nome longo do declarante)
            alvo = next((c for c, b in ultimos.items() if 0 < y - b[1] <= 12 and abs(x - b[0]) <= folga), None)
        if not alvo:
            continue
        v = valores[alvo]
        v.setdefault("_pedacos", []).append(s)
        v["bbox"] = _juntar(v["bbox"], s["bbox"])
        ultimos[alvo] = (v["bbox"][0], y)  # início da caixa e altura da última linha
    for v in valores.values():  # junta os pedaços por linha, da esquerda para a direita
        pedacos = sorted(v.pop("_pedacos", []), key=lambda s: s["bbox"][1])
        linhas: list[list[dict]] = []
        for s in pedacos:
            if linhas and s["bbox"][1] - linhas[-1][0]["bbox"][1] <= 5:
                linhas[-1].append(s)
            else:
                linhas.append([s])
        if linhas:
            v["texto"] = " ".join(s["texto"] for linha in linhas for s in sorted(linha, key=lambda s: s["bbox"][0]))

    if tipo == "certidao_casamento":  # topo: "NOME ATUAL DOS CÔNJUGES" / "NÚMERO DO CPF", duas linhas cada
        topo = next((r["bbox"][1] for r in rotulos if r["texto"].startswith("NOME ATUAL")), None)
        mat = next((r["bbox"][1] for r in rotulos if r["texto"] == "Matrícula"), None)
        if topo is not None and mat is not None:
            linhas = sorted((s for s in spans if not s["rotulo"] and topo < s["bbox"][1] < mat),
                            key=lambda s: (round(s["bbox"][1]), s["bbox"][0]))
            # cada linha (nome à esquerda, CPF à direita) é um cônjuge; a linha conta mesmo com o nome em branco
            fileiras: list[float] = []
            for s in linhas:
                if not fileiras or s["bbox"][1] - fileiras[-1] > 6:
                    fileiras.append(s["bbox"][1])
            for s in linhas:
                n = 1 + min(range(len(fileiras)), key=lambda i: abs(fileiras[i] - s["bbox"][1]))
                if n > 2:
                    continue
                prefixo = "nome" if s["bbox"][0] < largura * 0.6 else "cpf"
                valores[f"conjuge{n}_{prefixo}"] = {"texto": s["texto"], "confianca": 1.0, "bbox": s["bbox"], "pagina": 0}

    # rodapé (CNS, oficial, local/data de emissão): procura em todas as páginas
    for n, texto_pagina in enumerate(textos):
        def achar(padrao):
            m = re.search(padrao, texto_pagina)
            return m.group(1).strip() if m else None
        cns = achar(r"CNS N[ºo°]\s*(\d+)")
        if cns and "cns_oficio" not in valores:
            valores["cns_oficio"] = {"texto": cns, "confianca": 1.0, "bbox": _caixa_de(spans_paginas[n], "CNS N"), "pagina": n}
        oficial = achar(r"\n([^\n]+?) - Oficial\s*\n")
        if oficial and "oficial_nome" not in valores:
            valores["oficial_nome"] = {"texto": oficial, "confianca": 1.0, "bbox": _caixa_de(spans_paginas[n], oficial), "pagina": n}
        emissao = achar(r"\n([^\n]+? - [A-Z]{2}, \d{1,2}/\d{1,2}/\d{4})\.?\s*\n")
        if emissao and "data_emissao" not in valores:
            valores["data_emissao"] = {"texto": emissao, "confianca": 1.0, "bbox": _caixa_de(spans_paginas[n], emissao), "pagina": n}

    for v in valores.values():  # limpeza leve
        v["texto"] = re.sub(r"\s+", " ", v["texto"]).strip()
    for campo in ("horario_nascimento", "horario_obito"):
        if valores.get(campo):
            valores[campo]["texto"] = re.sub(r"\s*horas?$", "", valores[campo]["texto"], flags=re.I)
    return {"valores": valores, "tipo": tipo, "tamanho": (largura, altura)}


def _caixa_de(spans: list[dict], texto: str):
    for s in spans:
        if texto in s["texto"] or (s["texto"] in texto and len(s["texto"]) > 3):
            return s["bbox"]
    return None
