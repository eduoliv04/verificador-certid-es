"""Regras de preenchimento da Certidão de Óbito (Provimento CNJ nº 182/2024, Anexo VI).

Cada regra recebe os valores lidos {campo: texto} e devolve uma lista de Resultado.
status: "ok" (passou), "erro" (documento inválido) ou "aviso" (não deu para conferir).
"""
from __future__ import annotations

import csv
import re
import unicodedata
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

try:  # com o gerador instalado ao lado, usa as tabelas dele (inclui os municípios das sintéticas)
    from src.semantic.data import LOCATION_PROFILES, UF_VALUES
    from src.semantic.generators import matricula_check_digits
except ImportError:  # verificador sozinho: a lista do IBGE já cobre todos os municípios
    from poc.base import UF_VALUES, matricula_check_digits
    LOCATION_PROFILES = []

MESES = ("janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto",
         "setembro", "outubro", "novembro", "dezembro")
# Código do livro na matrícula: 4 = Livro C (óbito), 5 = Livro C-Auxiliar (natimorto)
LIVROS_OBITO = {"4", "5"}
OBRIGATORIOS = {
    "nome": "Nome do falecido", "matricula": "Matrícula", "dia_obito": "Dia do falecimento",
    "mes_obito": "Mês do falecimento", "ano_obito": "Ano do falecimento",
    "municipio_falecimento": "Município de falecimento", "uf_falecimento": "UF de falecimento",
    "sexo": "Sexo", "dia_registro": "Dia do registro", "mes_registro": "Mês do registro",
    "ano_registro": "Ano do registro", "nome_declarante": "Nome do declarante",
    "oficial_nome": "Nome do oficial",
}


NAO_CONSTA = {"NAO CONSTA", "N/C", "NC", "NAO INFORMADO", "IGNORADO", "IGNORADA"}


def _chave(texto: str) -> str:
    sem = "".join(c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", sem).strip().upper()


def chave_municipio(texto: str) -> str:
    """Nome do município normalizado: sem acentos, maiúsculas, hífen e apóstrofo ignorados."""
    return _chave(re.sub(r"[-'’`´]", " ", texto))


# Tabela município -> UF: lista oficial do IBGE (poc/dados/municipios_ibge.csv, 5.571 municípios),
# mais os municípios usados pelo gerador de certidões sintéticas.
MUNICIPIOS_IBGE = Path(__file__).resolve().parent / "dados" / "municipios_ibge.csv"
MUNICIPIO_UF: dict[str, set[str]] = {}
if MUNICIPIOS_IBGE.exists():
    with MUNICIPIOS_IBGE.open(encoding="utf-8") as _f:
        for _linha in csv.DictReader(_f, delimiter=";"):
            MUNICIPIO_UF.setdefault(chave_municipio(_linha["municipio"]), set()).add(_linha["uf"])
for _perfil in LOCATION_PROFILES:
    MUNICIPIO_UF.setdefault(chave_municipio(_perfil["city"]), set()).add(_perfil["uf"])


@dataclass
class Resultado:
    regra: str
    status: str
    campos: list[str]
    mensagem: str


def _v(valores: dict, campo: str) -> str:
    return re.sub(r"\s+", " ", str(valores.get(campo) or "")).strip()


def _data(valores: dict, prefixo: str) -> tuple[date | None, str | None]:
    try:
        d, m, a = (int(_v(valores, f"{p}_{prefixo}")) for p in ("dia", "mes", "ano"))
    except (ValueError, OverflowError):
        return None, "data incompleta ou ilegível"
    try:
        return date(a, m, d), None
    except (ValueError, OverflowError):
        return None, f"{d:02d}/{m:02d}/{a} não existe no calendário"


def cpf_valido(digitos: str) -> bool:
    if len(digitos) != 11 or len(set(digitos)) == 1:
        return False
    for tamanho in (9, 10):
        soma = sum(int(digitos[i]) * (tamanho + 1 - i) for i in range(tamanho))
        dv = (soma * 10) % 11 % 10
        if dv != int(digitos[tamanho]):
            return False
    return True


def _anos_completos(nascimento: date, referencia: date) -> int:
    return referencia.year - nascimento.year - ((referencia.month, referencia.day) < (nascimento.month, nascimento.day))


def _extenso(texto: str) -> tuple[int, int, int] | None:
    m = re.match(r"^(\d{1,2}) de ([a-zç]+) de (\d{4})$", texto.strip().lower())
    if not m or m.group(2) not in MESES:
        return None
    return int(m.group(1)), MESES.index(m.group(2)) + 1, int(m.group(3))


# --- números por extenso ("vinte e oito", "dois mil e quatorze") para a data de emissão ---
_UNIDADES = {"um": 1, "uma": 1, "dois": 2, "duas": 2, "tres": 3, "quatro": 4, "cinco": 5, "seis": 6, "sete": 7,
             "oito": 8, "nove": 9, "dez": 10, "onze": 11, "doze": 12, "treze": 13, "quatorze": 14, "catorze": 14,
             "quinze": 15, "dezesseis": 16, "dezessete": 17, "dezoito": 18, "dezenove": 19, "vinte": 20,
             "trinta": 30, "quarenta": 40, "cinquenta": 50, "sessenta": 60, "setenta": 70, "oitenta": 80,
             "noventa": 90, "cem": 100, "cento": 100, "duzentos": 200, "trezentos": 300, "quatrocentos": 400,
             "quinhentos": 500, "seiscentos": 600, "setecentos": 700, "oitocentos": 800, "novecentos": 900,
             "primeiro": 1}
_MESES_SEM_ACENTO = ("janeiro", "fevereiro", "marco", "abril", "maio", "junho", "julho", "agosto", "setembro",
                     "outubro", "novembro", "dezembro")


def _numero_por_extenso(texto: str) -> int | None:
    total, atual = 0, 0
    palavras = [p for p in texto.split() if p != "e"]
    if not palavras:
        return None
    for palavra in palavras:
        if palavra == "mil":
            total += (atual or 1) * 1000
            atual = 0
        elif palavra in _UNIDADES:
            atual += _UNIDADES[palavra]
        else:
            return None
    return total + atual


def data_por_extenso_em_palavras(texto: str) -> date | None:
    """'Porto Alegre - RS, vinte de novembro de dois mil e quatorze' -> date(2014, 11, 20)."""
    t = _chave(texto).lower()
    t = t.split(",", 1)[1] if "," in t else t
    m = re.search(r"([a-z ]+?) de (" + "|".join(_MESES_SEM_ACENTO) + r") de ([a-z ]+)$", t.strip())
    if not m:
        return None
    dia, ano = _numero_por_extenso(m.group(1).strip()), _numero_por_extenso(m.group(3).strip())
    if not dia or not ano:
        return None
    try:
        return date(ano, _MESES_SEM_ACENTO.index(m.group(2)) + 1, dia)
    except (ValueError, OverflowError):
        return None


def _data_extenso(texto: str) -> tuple[int, int, int] | None:
    """'10 de fevereiro de 1994' ou 'dez de fevereiro de um mil e novecentos e noventa e quatro'."""
    partes = _extenso(texto)
    if partes is None:
        d = data_por_extenso_em_palavras(texto)
        if d is None:
            m = _datas_em_palavras_invalidas(texto)
            return m
        partes = (d.day, d.month, d.year)
    return partes


def _datas_em_palavras_invalidas(texto: str) -> tuple[int, int, int] | None:
    """Data em palavras que não existe no calendário (ex.: 'trinta de fevereiro ...'): devolve os números."""
    t = _chave(texto).lower().strip()
    m = re.search(r"^([a-z ]+?) de (" + "|".join(_MESES_SEM_ACENTO) + r") de ([a-z ]+)$", t)
    if not m:
        return None
    dia, ano = _numero_por_extenso(m.group(1).strip()), _numero_por_extenso(m.group(3).strip())
    return (dia, _MESES_SEM_ACENTO.index(m.group(2)) + 1, ano) if dia and ano else None


def data_emissao(texto: str) -> date | None:
    """'São Paulo - SP, 15/10/2026' (certidão eletrônica) ou data por extenso em palavras."""
    m = re.search(r"(\d{1,2})/(\d{1,2})/(\d{4})", texto)
    if m:
        try:
            return date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
        except (ValueError, OverflowError):
            return None
    return data_por_extenso_em_palavras(texto)


# Código do livro E (transcrições e demais atos, art. 473, V do Provimento CNJ nº 182/2024)
LIVRO_TRANSCRICAO = "7"


def conferir_cns(valores: dict, digitos_matricula: str, r: list) -> None:
    """Os 6 primeiros algarismos da matrícula são o CNS do cartório (art. 473, I).
    Só aviso: um cartório que incorporou outro mantém o CNS do acervo de origem (art. 473, §1º)."""
    cns = re.sub(r"\D", "", _v(valores, "cns_oficio"))
    if not cns:
        return
    if cns.zfill(6)[-6:] == digitos_matricula[:6]:
        r.append(Resultado("cns", "ok", ["cns_oficio", "matricula"], "CNS do cartório confere com a matrícula"))
    else:
        r.append(Resultado("cns", "aviso", ["cns_oficio", "matricula"],
                           f"CNS do cartório ({cns}) diferente do início da matrícula ({digitos_matricula[:6]}): "
                           "confirme se o registro vem de um cartório incorporado"))


def verificar(valores: dict, hoje: date | None = None, transcricao: bool = False) -> list[Resultado]:
    hoje = hoje or date.today()
    r: list[Resultado] = []

    # 1. Campos obrigatórios
    for campo, nome in OBRIGATORIOS.items():
        if not _v(valores, campo):
            r.append(Resultado("campo_obrigatorio", "erro", [campo], f"{nome} não preenchido"))
    if not any(x.campos == ["nome"] for x in r):
        r.append(Resultado("campo_obrigatorio", "ok", list(OBRIGATORIOS), "Campos obrigatórios preenchidos"))

    # 2. CPF
    cpf = _v(valores, "cpf")
    if cpf and _chave(cpf) in NAO_CONSTA:
        r.append(Resultado("cpf", "ok", ["cpf"], "CPF não consta (permitido em registros antigos)"))
    elif cpf:
        digitos = re.sub(r"\D", "", cpf)
        if not re.fullmatch(r"\d{3}\.\d{3}\.\d{3}-\d{2}", cpf):
            r.append(Resultado("cpf", "erro", ["cpf"], f"CPF fora do formato 000.000.000-00 ({cpf})"))
        elif not cpf_valido(digitos):
            r.append(Resultado("cpf", "erro", ["cpf"], f"CPF {cpf} inválido: dígito verificador não confere"))
        else:
            r.append(Resultado("cpf", "ok", ["cpf"], "CPF válido"))

    # 3. Matrícula (32 algarismos: CNS, acervo, 55, ano, livro, nº livro, folha, termo, DV)
    matricula = _v(valores, "matricula")
    if matricula:
        d = re.sub(r"\D", "", matricula)
        if len(d) != 32:
            r.append(Resultado("matricula", "erro", ["matricula"], f"Matrícula deve ter 32 algarismos (lida com {len(d)})"))
        else:
            problemas = []
            if matricula_check_digits(d[:30]) != d[30:]:
                problemas.append(f"dígito verificador {d[30:]} não confere (esperado {matricula_check_digits(d[:30])})")
            if d[8:10] != "55":
                problemas.append(f"código do serviço deve ser 55 (lido {d[8:10]})")
            livros = LIVROS_OBITO | ({LIVRO_TRANSCRICAO} if transcricao else set())
            if d[14] not in livros:
                problemas.append(f"código do livro {d[14]} não é de óbito ({'/'.join(sorted(livros))})")
            ano_reg = _v(valores, "ano_registro")
            if ano_reg and d[10:14] != ano_reg:
                problemas.append(f"ano na matrícula ({d[10:14]}) difere do ano do registro ({ano_reg})")
            if problemas:
                r.append(Resultado("matricula", "erro", ["matricula"], "Matrícula inválida: " + "; ".join(problemas)))
            else:
                r.append(Resultado("matricula", "ok", ["matricula"], "Matrícula válida"))
            conferir_cns(valores, d, r)

    # 4. Datas existem no calendário
    obito, e_obito = _data(valores, "obito")
    nascimento, e_nasc = _data(valores, "nascimento")
    registro, e_reg = _data(valores, "registro")
    for nome, campos, erro in (("Data do falecimento", ["dia_obito", "mes_obito", "ano_obito"], e_obito),
                               ("Data de nascimento", ["dia_nascimento", "mes_nascimento", "ano_nascimento"], e_nasc),
                               ("Data do registro", ["dia_registro", "mes_registro", "ano_registro"], e_reg)):
        if erro and "incompleta" in erro and nome == "Data de nascimento" and not any(_v(valores, c) for c in campos):
            continue  # nascimento ignorado é permitido
        if erro:
            r.append(Resultado("data_valida", "erro", campos, f"{nome} inválida: {erro}"))
        else:
            r.append(Resultado("data_valida", "ok", campos, f"{nome} válida"))

    # 5. Ordem das datas: nascimento ≤ falecimento ≤ registro ≤ hoje
    if nascimento and obito:
        if nascimento > obito:
            r.append(Resultado("cronologia", "erro", ["dia_nascimento", "mes_nascimento", "ano_nascimento"],
                               f"Nascimento ({nascimento:%d/%m/%Y}) posterior ao falecimento ({obito:%d/%m/%Y})"))
        else:
            r.append(Resultado("cronologia", "ok", ["ano_nascimento", "ano_obito"], "Nascimento antes do falecimento"))
    if obito and registro:
        if registro < obito:
            r.append(Resultado("cronologia", "erro", ["dia_registro", "mes_registro", "ano_registro"],
                               f"Registro ({registro:%d/%m/%Y}) anterior ao falecimento ({obito:%d/%m/%Y})"))
        else:
            r.append(Resultado("cronologia", "ok", ["ano_obito", "ano_registro"], "Registro depois do falecimento"))
    if registro and registro > hoje:
        r.append(Resultado("cronologia", "erro", ["ano_registro"], f"Registro ({registro:%d/%m/%Y}) em data futura"))

    # 6. Idade = anos completos entre nascimento e falecimento
    idade = _v(valores, "idade")
    if idade and nascimento and obito and nascimento <= obito:
        # "66", "66 ANOS", "1 ANO", "3 MESES", "12 DIAS", "5 HORAS"
        mi = re.fullmatch(r"(\d+)\s*(ANOS?|MES|MESES|DIAS?|HORAS?)?", _chave(idade))
        numero, unidade = (int(mi.group(1)), (mi.group(2) or "ANOS")[:3]) if mi else (None, "ANO")
        if unidade == "ANO":
            esperado, nome_unidade = _anos_completos(nascimento, obito), "anos"
        elif unidade == "MES":
            esperado = (obito.year - nascimento.year) * 12 + obito.month - nascimento.month - (obito.day < nascimento.day)
            nome_unidade = "meses"
        elif unidade == "DIA":
            esperado, nome_unidade = (obito - nascimento).days, "dias"
        else:  # horas: nasceu e morreu no mesmo dia (ou de um dia para o outro)
            esperado, nome_unidade = numero if (obito - nascimento).days <= 1 else None, "horas"
        if numero is not None and numero == esperado:
            r.append(Resultado("idade", "ok", ["idade"], "Idade coerente com as datas"))
        else:
            r.append(Resultado("idade", "erro", ["idade"],
                               f"Idade {idade} não corresponde às datas (deveria ser {esperado} {nome_unidade})"))

    # 7. Data por extenso igual à data numérica
    for prefixo, campo_ext, data_num, nome in (("obito", "data_obito_extenso", obito, "do falecimento"),
                                               ("registro", "data_registro_extenso", registro, "do registro")):
        texto = _v(valores, campo_ext)
        if not texto:
            continue
        partes = _data_extenso(texto)
        numeros = tuple(_v(valores, f"{p}_{prefixo}") for p in ("dia", "mes", "ano"))
        if partes is None:
            r.append(Resultado("extenso", "aviso", [campo_ext], f"Não foi possível interpretar a data {nome} por extenso ({texto})"))
        elif all(x.isdigit() for x in numeros) and partes != tuple(int(x) for x in numeros):
            r.append(Resultado("extenso", "erro", [campo_ext, f"dia_{prefixo}"],
                               f"Data {nome} por extenso ({texto}) diverge da data numérica "
                               f"({'/'.join(numeros)})"))
        else:
            r.append(Resultado("extenso", "ok", [campo_ext], f"Data {nome} por extenso confere"))

    # 8. UF válida e coerente com o município
    for mun, uf, nome in (("municipio_falecimento", "uf_falecimento", "falecimento"),
                          ("municipio_naturalidade", "uf_naturalidade", "naturalidade"),
                          ("municipio_sepultamento", "uf_sepultamento", "sepultamento")):
        m, u = _v(valores, mun), _v(valores, uf)
        if not u:
            continue
        if uf == "uf_naturalidade" and _chave(u) in NAO_CONSTA:
            r.append(Resultado("uf_municipio", "ok", [uf], f"Naturalidade fora do Brasil ou não consta ({m or u})"))
            continue
        if u not in UF_VALUES:
            r.append(Resultado("uf_municipio", "erro", [uf], f"UF de {nome} inexistente ({u})"))
            continue
        ufs = MUNICIPIO_UF.get(chave_municipio(m)) if m else None
        if ufs is None:
            r.append(Resultado("uf_municipio", "aviso", [mun, uf], f"Município de {nome} ({m}) não encontrado na lista do IBGE; UF não conferida"))
        elif u not in ufs:
            r.append(Resultado("uf_municipio", "erro", [mun, uf],
                               f"Município de {nome} {m} pertence a {'/'.join(sorted(ufs))}, não a {u}"))
        else:
            r.append(Resultado("uf_municipio", "ok", [mun, uf], f"{m} – {u} confere"))

    # 9. Horário do falecimento
    hora = _v(valores, "horario_obito")
    if hora:
        mh = re.fullmatch(r"(\d{2}):(\d{2})", hora)
        if not mh or int(mh.group(1)) > 23 or int(mh.group(2)) > 59:
            r.append(Resultado("horario", "erro", ["horario_obito"], f"Horário do falecimento inválido ({hora})"))
        else:
            r.append(Resultado("horario", "ok", ["horario_obito"], "Horário válido"))

    # 10. Estado civil escrito no gênero do sexo ("casada" só para feminino, "viúvo" só para masculino)
    sexo, estado = _chave(_v(valores, "sexo")), _chave(_v(valores, "estado_civil"))
    # só quando está escrito claramente num gênero ("CASADO(A)", "CASADO ( A )" etc. não contam)
    me = re.fullmatch(r"(CASAD|SOLTEIR|VIUV|DIVORCIAD|SEPARAD|DESQUITAD)([OA])( JUDICIALMENTE)?", estado)
    if sexo in ("MASCULINO", "FEMININO") and me:
        feminino, masculino = me.group(2) == "A", me.group(2) == "O"
        if (feminino and sexo == "MASCULINO") or (masculino and sexo == "FEMININO"):
            r.append(Resultado("estado_civil", "erro", ["estado_civil", "sexo"],
                               f"Estado civil \"{_v(valores, 'estado_civil')}\" não concorda com o sexo {_v(valores, 'sexo').lower()}"))
        elif feminino or masculino:
            r.append(Resultado("estado_civil", "ok", ["estado_civil"], "Estado civil concorda com o sexo"))

    # 11. Filhos: quantidade declarada = nomes listados; nenhum filho mais velho que o(a) falecido(a)
    filhos = _v(valores, "existencia_filhos")
    if filhos:
        idades = [int(x) for x in re.findall(r"(\d+) anos?\b", filhos, flags=re.I)]
        mq = re.match(r"deixou (\d+) filhos?\s*:", filhos, flags=re.I)
        if mq and idades and int(mq.group(1)) != len(idades):
            r.append(Resultado("filhos", "erro", ["existencia_filhos"],
                               f"Diz que deixou {mq.group(1)} filho(s), mas lista {len(idades)}"))
        elif idades and nascimento and obito and nascimento <= obito and max(idades) >= _anos_completos(nascimento, obito):
            r.append(Resultado("filhos", "erro", ["existencia_filhos", "idade"],
                               f"Filho(a) com {max(idades)} anos não pode ser mais velho(a) que o(a) falecido(a) "
                               f"({_anos_completos(nascimento, obito)} anos)"))
        elif idades:
            r.append(Resultado("filhos", "ok", ["existencia_filhos"], "Filhos coerentes (quantidade e idades)"))
    return r


CONFIANCA_MINIMA = 0.6


def rebaixar_incertos(resultados: list[Resultado], confiancas: dict[str, float]) -> list[Resultado]:
    """Leitura por OCR: um erro que depende de campo lido com pouca confiança vira aviso
    ("possível erro, conferir manualmente") em vez de reprovar a certidão. Campo vazio não é rebaixado."""
    saida = []
    for r in resultados:
        incertos = [c for c in r.campos if c in confiancas and 0 < confiancas[c] < CONFIANCA_MINIMA]
        if r.status == "erro" and incertos:
            if r.regra == "campo_obrigatorio":
                msg = f"Campo com escrita que não foi possível ler; conferir manualmente: {r.mensagem}"
            else:
                msg = f"Possível erro (leitura incerta de {', '.join(incertos)}; conferir manualmente): {r.mensagem}"
            r = Resultado(r.regra, "aviso", r.campos, msg)
        saida.append(r)
    return saida


def resumo(resultados: list[Resultado]) -> dict:
    erros = [asdict(x) for x in resultados if x.status == "erro"]
    return {"valido": not erros, "erros": erros,
            "avisos": [asdict(x) for x in resultados if x.status == "aviso"],
            "verificacoes": [asdict(x) for x in resultados]}
