"""Regras de preenchimento da Certidão de Casamento (Provimento CNJ nº 182/2024, Anexo V).

Mesmo formato das regras do óbito e do nascimento: recebe {campo: texto lido} e devolve
uma lista de Resultado com status "ok", "erro" ou "aviso".
Base legal das regras de conteúdo: Código Civil (arts. 1.517, 1.521, 1.565, 1.571, 1.640, 1.641),
Lei 13.811/2019 (fim do casamento abaixo dos 16 anos) e Lei 6.015/73.
"""
from __future__ import annotations

import re
from datetime import date

from poc.regras import (LIVRO_TRANSCRICAO, conferir_cns, MUNICIPIO_UF, UF_VALUES, Resultado, _chave, _data_extenso, _v, chave_municipio,
                        cpf_valido, data_emissao, matricula_check_digits)

# Código do livro na matrícula: 2 = Livro B (casamento), 3 = Livro B-Auxiliar (religioso com efeito civil),
# 7 = Livro E (transcrições, aceito só na certidão de transcrição)
LIVROS_CASAMENTO = {"2", "3"}
REGIMES = {"COMUNHAO PARCIAL DE BENS", "COMUNHAO UNIVERSAL DE BENS", "SEPARACAO TOTAL DE BENS",
           "SEPARACAO CONVENCIONAL DE BENS", "SEPARACAO OBRIGATORIA DE BENS", "SEPARACAO LEGAL DE BENS",
           "PARTICIPACAO FINAL NOS AQUESTOS"}
ESTADOS_PERMITIDOS = {"SOLTEIRO", "SOLTEIRA", "DIVORCIADO", "DIVORCIADA", "VIUVO", "VIUVA"}
ESTADOS_IMPEDIDOS = {"CASADO", "CASADA", "SEPARADO JUDICIALMENTE", "SEPARADA JUDICIALMENTE"}
SEM_AVERBACAO = ("NADA CONSTA", "NAO CONSTA", "NAO HA", "SEM AVERBACAO")
LEI_13811 = date(2019, 3, 13)   # a partir daqui ninguém com menos de 16 anos pode casar
LEI_12344 = date(2010, 12, 10)  # separação obrigatória passa de 60 para 70 anos

OBRIGATORIOS = {
    "matricula": "Matrícula", "conjuge1_nome": "Nome atual do 1º cônjuge", "conjuge2_nome": "Nome atual do 2º cônjuge",
    "data_celebracao_extenso": "Data da celebração por extenso", "dia_celebracao": "Dia da celebração",
    "mes_celebracao": "Mês da celebração", "ano_celebracao": "Ano da celebração", "regime_bens": "Regime de bens",
    "data_registro_extenso": "Data do registro por extenso", "dia_registro": "Dia do registro",
    "mes_registro": "Mês do registro", "ano_registro": "Ano do registro", "oficial_nome": "Nome do oficial",
} | {f"conjuge{n}_{c}": f"{t} do {n}º cônjuge" for n in (1, 2) for c, t in (
    ("nome_habilitacao", "Nome na habilitação"), ("dia_nascimento", "Dia do nascimento"),
    ("mes_nascimento", "Mês do nascimento"), ("ano_nascimento", "Ano do nascimento"),
    ("nacionalidade", "Nacionalidade"), ("estado_civil", "Estado civil"), ("municipio", "Município de nascimento"),
    ("nome_atual_registro", "Nome que passou a utilizar"))}


def _data_num(valores: dict, dia: str, mes: str, ano: str, nome: str, r: list) -> date | None:
    campos = [dia, mes, ano]
    textos = [_v(valores, c) for c in campos]
    if not any(textos):
        return None
    if not all(t.isdigit() for t in textos):
        r.append(Resultado("data_valida", "erro", campos, f"Data {nome} incompleta ou ilegível"))
        return None
    d, m, a = (int(t) for t in textos)
    try:
        data = date(a, m, d)
    except (ValueError, OverflowError):
        r.append(Resultado("data_valida", "erro", campos, f"Data {nome} inválida: {d:02d}/{m:02d}/{a} não existe no calendário"))
        return None
    r.append(Resultado("data_valida", "ok", campos, f"Data {nome} válida"))
    return data


def _extenso_confere(valores: dict, campo_ext: str, data: date | None, prefixo: str, nome: str, r: list) -> None:
    texto = _v(valores, campo_ext)
    if not texto or data is None:
        return
    partes = _data_extenso(texto)
    if partes is None:
        r.append(Resultado("extenso", "aviso", [campo_ext], f"Não foi possível interpretar a data {nome} por extenso ({texto})"))
    elif partes != (data.day, data.month, data.year):
        r.append(Resultado("extenso", "erro", [campo_ext, f"dia_{prefixo}"],
                           f"Data {nome} por extenso ({texto}) diverge da numérica ({data:%d/%m/%Y})"))
    else:
        r.append(Resultado("extenso", "ok", [campo_ext], f"Data {nome} por extenso confere"))


def _idade(nascimento: date, referencia: date) -> int:
    return referencia.year - nascimento.year - ((referencia.month, referencia.day) < (nascimento.month, nascimento.day))


def verificar(valores: dict, hoje: date | None = None, transcricao: bool = False) -> list[Resultado]:
    hoje = hoje or date.today()
    r: list[Resultado] = []

    # 1. Campos obrigatórios (UF só para quem é brasileiro: estrangeiro nascido fora usa "N/C")
    obrig = dict(OBRIGATORIOS)
    for n in (1, 2):
        if _chave(_v(valores, f"conjuge{n}_nacionalidade")) in ("BRASILEIRA", "BRASILEIRO"):
            obrig[f"conjuge{n}_uf"] = f"UF de nascimento do {n}º cônjuge"
    faltando = [c for c in obrig if not _v(valores, c)]
    for c in faltando:
        r.append(Resultado("campo_obrigatorio", "erro", [c], f"{obrig[c]} não preenchido"))
    if not faltando:
        r.append(Resultado("campo_obrigatorio", "ok", list(obrig), "Campos obrigatórios preenchidos"))

    # 2. CPF de cada cônjuge (pode vir "NÃO CONSTA")
    for n in (1, 2):
        campo = f"conjuge{n}_cpf"
        cpf = _v(valores, campo)
        if not cpf or _chave(cpf) in ("NAO CONSTA", "N/C"):
            continue
        if not re.fullmatch(r"\d{3}\.\d{3}\.\d{3}-\d{2}", cpf):
            r.append(Resultado("cpf", "erro", [campo], f"CPF do {n}º cônjuge fora do formato 000.000.000-00 ({cpf})"))
        elif not cpf_valido(re.sub(r"\D", "", cpf)):
            r.append(Resultado("cpf", "erro", [campo], f"CPF do {n}º cônjuge ({cpf}) inválido: dígito verificador não confere"))
        else:
            r.append(Resultado("cpf", "ok", [campo], f"CPF do {n}º cônjuge válido"))

    # 3. Datas que existem no calendário, e por extenso igual à numérica
    nasc = {n: _data_num(valores, f"conjuge{n}_dia_nascimento", f"conjuge{n}_mes_nascimento",
                         f"conjuge{n}_ano_nascimento", f"de nascimento do {n}º cônjuge", r) for n in (1, 2)}
    celebracao = _data_num(valores, "dia_celebracao", "mes_celebracao", "ano_celebracao", "da celebração", r)
    registro = _data_num(valores, "dia_registro", "mes_registro", "ano_registro", "do registro", r)
    _extenso_confere(valores, "data_celebracao_extenso", celebracao, "celebracao", "da celebração", r)
    _extenso_confere(valores, "data_registro_extenso", registro, "registro", "do registro", r)

    # 4. Ordem das datas: nascimento < celebração ≤ registro ≤ emissão ≤ hoje
    if celebracao:
        for n in (1, 2):
            if nasc[n] and nasc[n] >= celebracao:
                r.append(Resultado("cronologia", "erro", [f"conjuge{n}_ano_nascimento", "dia_celebracao"],
                                   f"Nascimento do {n}º cônjuge ({nasc[n]:%d/%m/%Y}) não é anterior à celebração ({celebracao:%d/%m/%Y})"))
    if celebracao and registro:
        if registro < celebracao:
            r.append(Resultado("cronologia", "erro", ["dia_registro", "dia_celebracao"],
                               f"Registro do casamento ({registro:%d/%m/%Y}) anterior à celebração ({celebracao:%d/%m/%Y})"))
        else:
            r.append(Resultado("cronologia", "ok", ["dia_registro"], "Registro na data da celebração ou depois"))
    emissao = data_emissao(_v(valores, "data_emissao")) if _v(valores, "data_emissao") else None
    if emissao:
        if registro and emissao < registro:
            r.append(Resultado("cronologia", "erro", ["data_emissao"],
                               f"Certidão emitida ({emissao:%d/%m/%Y}) antes do registro ({registro:%d/%m/%Y})"))
        elif emissao > hoje:
            r.append(Resultado("cronologia", "erro", ["data_emissao"], f"Data de emissão ({emissao:%d/%m/%Y}) no futuro"))
        # averbações não podem ter data posterior à emissão da própria certidão
        for d, m, a in re.findall(r"\b(\d{2})/(\d{2})/(\d{4})\b", _v(valores, "averbacoes")):
            try:
                quando = date(int(a), int(m), int(d))
            except (ValueError, OverflowError):
                continue
            if quando > emissao:
                r.append(Resultado("cronologia", "erro", ["averbacoes"],
                                   f"Averbação com data {d}/{m}/{a}, posterior à emissão da certidão ({emissao:%d/%m/%Y})"))
                break

    # 5. Idade para casar (CC art. 1.517; Lei 13.811/2019) e separação obrigatória (CC art. 1.641, II)
    if celebracao:
        idades = {n: _idade(nasc[n], celebracao) for n in (1, 2) if nasc[n] and nasc[n] < celebracao}
        for n, idade in idades.items():
            campos = [f"conjuge{n}_ano_nascimento"]
            if idade < 16 and celebracao >= LEI_13811:
                r.append(Resultado("idade_nupcial", "erro", campos,
                                   f"{n}º cônjuge tinha {idade} anos na celebração: desde a Lei 13.811/2019 não é permitido casar antes dos 16"))
            elif idade < 16:
                r.append(Resultado("idade_nupcial", "aviso", campos,
                                   f"{n}º cônjuge tinha {idade} anos na celebração: só era possível com autorização judicial"))
            else:
                r.append(Resultado("idade_nupcial", "ok", campos, f"Idade do {n}º cônjuge permite o casamento"))
        limite = 70 if celebracao >= LEI_12344 else 60
        regime = _chave(_v(valores, "regime_bens"))
        idosos = [n for n, i in idades.items() if i >= limite]
        if idosos and regime and "OBRIGATORIA" not in regime and "LEGAL" not in regime:
            r.append(Resultado("regime_bens", "aviso", ["regime_bens"] + [f"conjuge{n}_ano_nascimento" for n in idosos],
                               f"Cônjuge com {limite} anos ou mais e regime \"{_v(valores, 'regime_bens')}\": a lei impõe separação "
                               "obrigatória, salvo escritura pública que a afaste (STF, Tema 1.236)"))

    # 6. Regime de bens reconhecido (CC arts. 1.640 e seguintes)
    regime = _v(valores, "regime_bens")
    if regime:
        if _chave(regime) not in REGIMES:
            r.append(Resultado("regime_bens", "erro", ["regime_bens"], f"Regime de bens não reconhecido ({regime})"))
        else:
            r.append(Resultado("regime_bens", "ok", ["regime_bens"], "Regime de bens reconhecido"))

    # 7. Estado civil antes do casamento: casado ou só separado judicialmente ainda não pode casar
    #    (CC art. 1.521, VI; a separação judicial não desfaz o vínculo, art. 1.571 §1º)
    for n in (1, 2):
        campo = f"conjuge{n}_estado_civil"
        ec = _v(valores, campo)
        if not ec:
            continue
        chave = re.sub(r"\s*\(\s*A\s*\)", "", _chave(ec))  # "SOLTEIRO(A)" / "CASADO ( A )" -> forma pura
        if chave in ESTADOS_IMPEDIDOS:
            r.append(Resultado("estado_civil", "erro", [campo],
                               f"{n}º cônjuge era \"{ec}\" na habilitação: ainda casado(a), não podia casar de novo (CC art. 1.521, VI)"))
        elif chave not in ESTADOS_PERMITIDOS:
            r.append(Resultado("estado_civil", "erro", [campo], f"Estado civil do {n}º cônjuge não reconhecido ({ec})"))
        else:
            r.append(Resultado("estado_civil", "ok", [campo], f"Estado civil do {n}º cônjuge permite o casamento"))

    # 8. Nomes: sobrenome só pode ser acrescentado do outro cônjuge (CC art. 1.565 §1º) e o nome atual
    #    só difere do adotado no casamento se houver averbação que o explique
    sem_averbacao = _chave(_v(valores, "averbacoes")).startswith(SEM_AVERBACAO)
    for n in (1, 2):
        outro = 3 - n
        adotado, atual = _v(valores, f"conjuge{n}_nome_atual_registro"), _v(valores, f"conjuge{n}_nome")
        habil, habil_outro = _v(valores, f"conjuge{n}_nome_habilitacao"), _v(valores, f"conjuge{outro}_nome_habilitacao")
        if adotado and habil and habil_outro:
            permitidas = set(_chave(habil).split()) | set(_chave(habil_outro).split())
            novas = [p for p in adotado.split() if _chave(p) not in permitidas]
            if novas:
                r.append(Resultado("nome_casamento", "aviso", [f"conjuge{n}_nome_atual_registro"],
                                   f"{n}º cônjuge passou a usar \"{' '.join(novas)}\", que não vem do seu nome nem do nome do outro cônjuge"))
            else:
                r.append(Resultado("nome_casamento", "ok", [f"conjuge{n}_nome_atual_registro"], f"Nome adotado pelo {n}º cônjuge coerente"))
        if adotado and atual and _chave(adotado) != _chave(atual) and sem_averbacao:
            r.append(Resultado("nome_casamento", "erro", [f"conjuge{n}_nome", f"conjuge{n}_nome_atual_registro"],
                               f"Nome atual do {n}º cônjuge ({atual}) difere do adotado no casamento ({adotado}) sem averbação que o explique"))

    # 9. Matrícula (32 algarismos: CNS, acervo, 55, ano, livro, nº livro, folha, termo, DV)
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
            livros = LIVROS_CASAMENTO | ({LIVRO_TRANSCRICAO} if transcricao else set())
            if d[14] not in livros:
                problemas.append(f"código do livro {d[14]} não é de casamento ({'/'.join(sorted(livros))})")
            if registro and d[10:14] != str(registro.year):
                problemas.append(f"ano na matrícula ({d[10:14]}) difere do ano do registro ({registro.year})")
            if problemas:
                r.append(Resultado("matricula", "erro", ["matricula"], "Matrícula inválida: " + "; ".join(problemas)))
            else:
                r.append(Resultado("matricula", "ok", ["matricula"], "Matrícula válida"))
            conferir_cns(valores, d, r)

    # 10. Município e UF de nascimento de cada cônjuge (lista do IBGE). Estrangeiro: nasceu fora, UF "N/C".
    for n in (1, 2):
        mun, uf = f"conjuge{n}_municipio", f"conjuge{n}_uf"
        m, u = _v(valores, mun), _v(valores, uf)
        brasileiro = _chave(_v(valores, f"conjuge{n}_nacionalidade")) in ("BRASILEIRA", "BRASILEIRO")
        if not brasileiro:
            if u and u not in ("N/C", "NC") and u in UF_VALUES:
                r.append(Resultado("uf_municipio", "aviso", [mun, uf],
                                   f"{n}º cônjuge estrangeiro(a) com UF brasileira ({u}): conferir naturalidade"))
            continue
        if not u:
            continue
        if u not in UF_VALUES:
            r.append(Resultado("uf_municipio", "erro", [uf], f"UF de nascimento do {n}º cônjuge inexistente ({u})"))
            continue
        if not m:
            continue
        ufs = MUNICIPIO_UF.get(chave_municipio(m))
        if ufs is None:
            r.append(Resultado("uf_municipio", "aviso", [mun, uf], f"Município de nascimento do {n}º cônjuge ({m}) não encontrado na lista do IBGE; UF não conferida"))
        elif u not in ufs:
            r.append(Resultado("uf_municipio", "erro", [mun, uf], f"Município de nascimento do {n}º cônjuge, {m}, pertence a {'/'.join(sorted(ufs))}, não a {u}"))
        else:
            r.append(Resultado("uf_municipio", "ok", [mun, uf], f"{m} – {u} confere"))
    return r
