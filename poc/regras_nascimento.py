"""Regras de preenchimento da Certidão de Nascimento (Provimento CNJ nº 182/2024, Anexo IV).

Mesmo formato das regras do óbito (poc/regras.py): recebe {campo: texto lido} e devolve
uma lista de Resultado com status "ok", "erro" ou "aviso".
"""
from __future__ import annotations

import re
from datetime import date

from poc.regras import (MUNICIPIO_UF, chave_municipio, UF_VALUES, Resultado, _chave, _data_extenso, _datas_em_palavras_invalidas,
                        _extenso, _numero_por_extenso, _v, cpf_valido, data_emissao, data_por_extenso_em_palavras,
                        matricula_check_digits, LIVRO_TRANSCRICAO, conferir_cns)

# Código do livro na matrícula: 1 = Livro A (nascimento)
LIVROS_NASCIMENTO = {"1"}
OBRIGATORIOS = {
    "nome": "Nome do registrado", "matricula": "Matrícula", "data_nascimento_extenso": "Data de nascimento por extenso",
    "dia_nascimento": "Dia do nascimento", "mes_nascimento": "Mês do nascimento", "ano_nascimento": "Ano do nascimento",
    "municipio_nascimento": "Município de nascimento", "uf_nascimento": "UF de nascimento",
    "municipio_naturalidade": "Município da naturalidade", "uf_naturalidade": "UF da naturalidade",
    "sexo": "Sexo", "data_registro_extenso": "Data do registro",
    "oficial_nome": "Nome do oficial",
}

# A DNV só passou a ser exigida no registro com a Lei 12.662/2012
ANO_DNV = 2012


def verificar(valores: dict, hoje: date | None = None, transcricao: bool = False) -> list[Resultado]:
    hoje = hoje or date.today()
    r: list[Resultado] = []

    # 1. Campos obrigatórios
    faltando = [campo for campo in OBRIGATORIOS if not _v(valores, campo)]
    for campo in faltando:
        r.append(Resultado("campo_obrigatorio", "erro", [campo], f"{OBRIGATORIOS[campo]} não preenchido"))
    if not faltando:
        r.append(Resultado("campo_obrigatorio", "ok", list(OBRIGATORIOS), "Campos obrigatórios preenchidos"))

    # 2. Filiação: pelo menos um(a) genitor(a)
    if not (_v(valores, "genitor1_nome") or _v(valores, "genitor2_nome")):
        r.append(Resultado("filiacao", "erro", ["genitor1_nome", "genitor2_nome"], "Nenhum genitor informado na filiação"))
    else:
        r.append(Resultado("filiacao", "ok", ["genitor1_nome"], "Filiação informada"))

    # 3. CPF
    cpf = _v(valores, "cpf")
    if cpf:
        if not re.fullmatch(r"\d{3}\.\d{3}\.\d{3}-\d{2}", cpf):
            r.append(Resultado("cpf", "erro", ["cpf"], f"CPF fora do formato 000.000.000-00 ({cpf})"))
        elif not cpf_valido(re.sub(r"\D", "", cpf)):
            r.append(Resultado("cpf", "erro", ["cpf"], f"CPF {cpf} inválido: dígito verificador não confere"))
        else:
            r.append(Resultado("cpf", "ok", ["cpf"], "CPF válido"))

    # 4. Datas: nascimento (numérica) e registro (por extenso)
    nascimento = None
    try:
        d, m, a = (int(_v(valores, f"{p}_nascimento")) for p in ("dia", "mes", "ano"))
        try:
            nascimento = date(a, m, d)
            r.append(Resultado("data_valida", "ok", ["dia_nascimento", "mes_nascimento", "ano_nascimento"], "Data de nascimento válida"))
        except (ValueError, OverflowError):
            r.append(Resultado("data_valida", "erro", ["dia_nascimento", "mes_nascimento", "ano_nascimento"],
                               f"Data de nascimento inválida: {d:02d}/{m:02d}/{a} não existe no calendário"))
    except (ValueError, OverflowError):
        if any(_v(valores, f"{p}_nascimento") for p in ("dia", "mes", "ano")):
            r.append(Resultado("data_valida", "erro", ["dia_nascimento", "mes_nascimento", "ano_nascimento"],
                               "Data de nascimento incompleta ou ilegível"))
    registro = None
    texto_reg = _v(valores, "data_registro_extenso")
    if texto_reg:
        partes = _data_extenso(texto_reg)
        if partes is None:
            r.append(Resultado("data_valida", "aviso", ["data_registro_extenso"], f"Não foi possível interpretar a data do registro ({texto_reg})"))
        else:
            try:
                registro = date(partes[2], partes[1], partes[0])
                r.append(Resultado("data_valida", "ok", ["data_registro_extenso"], "Data do registro válida"))
            except (ValueError, OverflowError):
                r.append(Resultado("data_valida", "erro", ["data_registro_extenso"], f"Data do registro inexistente ({texto_reg})"))

    # 5. Data de nascimento por extenso igual à numérica
    texto_nasc = _v(valores, "data_nascimento_extenso")
    if texto_nasc:
        partes = _data_extenso(texto_nasc)
        numeros = tuple(_v(valores, f"{p}_nascimento") for p in ("dia", "mes", "ano"))
        if partes is None:
            r.append(Resultado("extenso", "aviso", ["data_nascimento_extenso"], f"Não foi possível interpretar a data de nascimento por extenso ({texto_nasc})"))
        elif all(x.isdigit() for x in numeros) and partes != tuple(int(x) for x in numeros):
            r.append(Resultado("extenso", "erro", ["data_nascimento_extenso", "dia_nascimento"],
                               f"Data de nascimento por extenso ({texto_nasc}) diverge da data numérica ({'/'.join(numeros)})"))
        else:
            r.append(Resultado("extenso", "ok", ["data_nascimento_extenso"], "Data de nascimento por extenso confere"))

    # 6. Ordem das datas: nascimento ≤ registro ≤ emissão ≤ hoje
    if nascimento and registro:
        if registro < nascimento:
            r.append(Resultado("cronologia", "erro", ["data_registro_extenso"],
                               f"Registro ({registro:%d/%m/%Y}) anterior ao nascimento ({nascimento:%d/%m/%Y})"))
        else:
            r.append(Resultado("cronologia", "ok", ["data_registro_extenso"], "Registro depois do nascimento"))
    if nascimento and nascimento > hoje:
        r.append(Resultado("cronologia", "erro", ["ano_nascimento"], f"Nascimento ({nascimento:%d/%m/%Y}) em data futura"))
    emissao = data_emissao(_v(valores, "data_emissao")) if _v(valores, "data_emissao") else None
    if registro and emissao:
        if emissao < registro:
            r.append(Resultado("cronologia", "erro", ["data_emissao"],
                               f"Certidão emitida ({emissao:%d/%m/%Y}) antes do registro ({registro:%d/%m/%Y})"))
        elif emissao > hoje:
            r.append(Resultado("cronologia", "erro", ["data_emissao"], f"Data de emissão ({emissao:%d/%m/%Y}) no futuro"))
        else:
            r.append(Resultado("cronologia", "ok", ["data_emissao"], "Emissão depois do registro"))

    # 7. Matrícula (32 algarismos: CNS, acervo, 55, ano, livro, nº livro, folha, termo, DV)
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
            livros = LIVROS_NASCIMENTO | ({LIVRO_TRANSCRICAO} if transcricao else set())
            if d[14] not in livros:
                problemas.append(f"código do livro {d[14]} não é de nascimento ({'/'.join(sorted(livros))})")
            if registro and d[10:14] != str(registro.year):
                problemas.append(f"ano na matrícula ({d[10:14]}) difere do ano do registro ({registro.year})")
            if problemas:
                r.append(Resultado("matricula", "erro", ["matricula"], "Matrícula inválida: " + "; ".join(problemas)))
            else:
                r.append(Resultado("matricula", "ok", ["matricula"], "Matrícula válida"))
            conferir_cns(valores, d, r)

    # 8. UF válida e coerente com o município
    for mun, uf, nome in (("municipio_nascimento", "uf_nascimento", "nascimento"),
                          ("municipio_naturalidade", "uf_naturalidade", "naturalidade"),
                          ("genitor1_municipio", "genitor1_uf", "nascimento do(a) genitor(a)"),
                          ("genitor2_municipio", "genitor2_uf", "nascimento do(a) segundo(a) genitor(a)")):
        m, u = _v(valores, mun), _v(valores, uf)
        if not u:
            continue
        if u not in UF_VALUES:
            r.append(Resultado("uf_municipio", "erro", [uf], f"UF de {nome} inexistente ({u})"))
            continue
        if not m:  # sem município não há o que cruzar; a UF existe
            r.append(Resultado("uf_municipio", "ok", [uf], f"UF de {nome} válida"))
            continue
        ufs = MUNICIPIO_UF.get(chave_municipio(m))
        if ufs is None:
            r.append(Resultado("uf_municipio", "aviso", [mun, uf], f"Município de {nome} ({m}) não encontrado na lista do IBGE; UF não conferida"))
        elif u not in ufs:
            r.append(Resultado("uf_municipio", "erro", [mun, uf], f"Município de {nome} {m} pertence a {'/'.join(sorted(ufs))}, não a {u}"))
        else:
            r.append(Resultado("uf_municipio", "ok", [mun, uf], f"{m} – {u} confere"))

    # 9. Horário de nascimento
    hora = _v(valores, "horario_nascimento")
    if hora:
        mh = re.fullmatch(r"(\d{2}):(\d{2})", hora)
        if not mh or int(mh.group(1)) > 23 or int(mh.group(2)) > 59:
            r.append(Resultado("horario", "erro", ["horario_nascimento"], f"Horário de nascimento inválido ({hora})"))
        else:
            r.append(Resultado("horario", "ok", ["horario_nascimento"], "Horário válido"))

    # 10. Número da DNV: 11 algarismos no formato XX-XXXXXXXX-X, ou só algarismos (11 ou 12),
    #     como vem nas certidões eletrônicas do ON-RCPN
    dnv = _v(valores, "numero_dnv")
    ano_ref = registro.year if registro else (nascimento.year if nascimento else None)
    if not dnv:
        if ano_ref is None or ano_ref >= ANO_DNV:
            r.append(Resultado("campo_obrigatorio", "erro", ["numero_dnv"], "Número da DNV não preenchido"))
            r[:] = [x for x in r if not (x.regra == "campo_obrigatorio" and x.status == "ok")]
    elif dnv:
        if not (re.fullmatch(r"\d{2}-\d{8}-\d", dnv) or re.fullmatch(r"\d{11,12}", dnv)):
            n = len(re.sub(r"\D", "", dnv))
            r.append(Resultado("dnv", "erro", ["numero_dnv"], f"Número da DNV com formato ou quantidade de algarismos errada (lido {dnv}, {n} algarismos)"))
        else:
            r.append(Resultado("dnv", "ok", ["numero_dnv"], "Número da DNV no formato correto"))
    return r
