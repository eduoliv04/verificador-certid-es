"""Testa a verificação em certidões eletrônicas reais (texto digital, modelo ON-RCPN).

1. Lê e confere todas as certidões da pasta (devem sair todas válidas).
2. Cria cópias com UM erro proposital cada (troca o valor de um campo no PDF) e confere se o
   erro é apontado com o motivo certo.

Uso: python -m poc.testar_reais "<pasta com os PDFs>" [--tipo certidao_obito] [--por-tipo 5]
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import re
import sys
from pathlib import Path

import fitz

from poc.documentos import TIPOS
from poc.leitor_digital import ler_certidao_eletronica
from poc.regras import MUNICIPIO_UF, _chave, chave_municipio, cpf_valido, resumo

RAIZ = Path(__file__).resolve().parent.parent
# erros que só existem nas certidões reais (regras que o gerador OCRSD ainda não injeta)
EXTRAS = {"certidao_obito": {"estado_civil_sexo": ("estado_civil", "estado_civil"),
                             "filhos_quantidade": ("filhos", "existencia_filhos")}}
_TROCA_GENERO = {"casado": "casada", "solteiro": "solteira", "viúvo": "viúva", "divorciado": "divorciada",
                 "separado judicialmente": "separada judicialmente"}
_TROCA_GENERO |= {b: a for a, b in _TROCA_GENERO.items()}


def _novo_cpf(cpf: str) -> str:
    d = re.sub(r"\D", "", cpf)
    for troca in range(1, 10):
        x = d[:10] + str((int(d[10]) + troca) % 10)
        if not cpf_valido(x):
            return f"{x[:3]}.{x[3:6]}.{x[6:9]}-{x[9:]}"
    raise ValueError(cpf)


def _trocas_obito(tipo: str, v: dict, rng: random.Random) -> dict[str, str] | None:
    """Campo -> novo texto (None = esta certidão não serve para este erro)."""
    if tipo == "cpf_invalido":
        return {"cpf": _novo_cpf(v["cpf"])} if re.fullmatch(r"[\d.\-]{14}", v["cpf"]) else None
    if tipo == "nome_ausente":
        return {"nome": ""}
    if tipo == "matricula_dv_invalido":
        m = v["matricula"]
        return {"matricula": m[:-2] + f"{(int(m[-2:]) + rng.randint(1, 98)) % 100:02d}"}
    if tipo == "data_obito_inexistente":
        return {"dia_obito": "31", "mes_obito": rng.choice(["02", "04", "06", "09", "11"])}
    if tipo == "registro_antes_obito":
        return {"ano_registro": str(int(v["ano_obito"]) - 1)}
    if tipo == "nascimento_apos_obito":
        return {"ano_nascimento": str(int(v["ano_obito"]) + 1)}
    if tipo == "idade_incoerente":
        mi = re.fullmatch(r"(\d+) (ANOS?|DIAS?|MESES)", v["idade"])
        return {"idade": f"{int(mi.group(1)) + rng.randint(2, 9)} {mi.group(2)}"} if mi else None
    if tipo == "uf_municipio_incoerente":  # só onde o município está na tabela (senão a UF não é conferida)
        ufs = MUNICIPIO_UF.get(_chave(v["municipio_falecimento"]))
        return {"uf_falecimento": rng.choice(sorted({"RJ", "MG", "PR", "BA", "SP"} - ufs))} if ufs else None
    if tipo == "data_extenso_divergente":
        texto = v["data_obito_extenso"]
        dia = texto.split(" de ")[0]
        return {"data_obito_extenso": ("vinte e um" if dia != "vinte e um" else "doze") + texto[len(dia):]}
    if tipo == "estado_civil_sexo":
        novo = _TROCA_GENERO.get(v["estado_civil"])
        return {"estado_civil": novo} if novo else None
    if tipo == "filhos_quantidade":
        m = re.match(r"Deixou (\d+) filhos?:", v["existencia_filhos"])
        return {"existencia_filhos": (m.group(0), f"Deixou {int(m.group(1)) + 1} filhos:")} if m else None
    raise ValueError(tipo)


def _trocas_casamento(tipo: str, v: dict, rng: random.Random) -> dict[str, str] | None:
    """Campo -> novo texto (None = esta certidão não serve para este erro)."""
    if tipo == "cpf_invalido":
        return {"conjuge2_cpf": _novo_cpf(v["conjuge2_cpf"])} if re.fullmatch(r"[\d.\-]{14}", v["conjuge2_cpf"]) else None
    if tipo == "nome_ausente":
        return {"conjuge1_nome": ""}
    if tipo == "matricula_dv_invalido":
        m = v["matricula"]
        return {"matricula": m[:-2] + f"{(int(m[-2:]) + rng.randint(1, 98)) % 100:02d}"}
    if tipo == "data_celebracao_inexistente":  # mexe nos três: a data numérica e a por extenso deixam de existir
        return {"dia_celebracao": "31", "mes_celebracao": "02"} if v["mes_registro"] != "02" else None
    if tipo == "registro_antes_celebracao":
        return {"ano_registro": str(int(v["ano_celebracao"]) - 1)}
    if tipo == "nascimento_apos_celebracao":
        return {"conjuge1_ano_nascimento": str(int(v["ano_celebracao"]) + 1)}
    if tipo == "celebracao_extenso_divergente":
        texto = v["data_celebracao_extenso"]
        dia = texto.split(" de ")[0]
        return {"data_celebracao_extenso": ("vinte e um" if dia != "vinte e um" else "doze") + texto[len(dia):]}
    if tipo == "uf_municipio_incoerente":
        ufs = MUNICIPIO_UF.get(chave_municipio(v["conjuge1_municipio"]))
        return {"conjuge1_uf": rng.choice(sorted({"RJ", "MG", "PR", "BA", "SP"} - ufs))} if ufs and v["conjuge1_uf"] in ufs else None
    if tipo == "estado_civil_impedido":
        ec = v["conjuge2_estado_civil"]
        return {"conjuge2_estado_civil": "Casada" if ec.endswith("a") else "Casado"}
    raise ValueError(tipo)


def _trocas(tipo: str, v: dict, rng: random.Random) -> dict[str, str]:
    """Campo -> novo texto, para inserir o erro do tipo pedido (certidão de nascimento)."""
    if tipo == "cpf_invalido":
        return {"cpf": _novo_cpf(v["cpf"])}
    if tipo == "nome_ausente":
        return {"nome": ""}
    if tipo == "matricula_dv_invalido":
        m = v["matricula"]
        dv = int(m[-2:])
        return {"matricula": m[:-2] + f"{(dv + rng.randint(1, 98)) % 100:02d}"}
    if tipo == "data_nascimento_inexistente":
        return {"dia_nascimento": "31", "mes_nascimento": rng.choice(["02", "04", "06", "09", "11"])}
    if tipo == "registro_antes_nascimento":
        return {"data_registro_extenso": "dois de janeiro de um mil e novecentos e noventa e quatro"}
    if tipo == "nascimento_extenso_divergente":
        texto = v["data_nascimento_extenso"]
        dia = texto.split(" de ")[0]
        novo = "vinte e um" if dia != "vinte e um" else "doze"
        return {"data_nascimento_extenso": novo + texto[len(dia):]}
    if tipo == "uf_municipio_nascimento_incoerente":
        return {"uf_nascimento": rng.choice(["RJ", "MG", "PR", "BA"])}
    if tipo == "filiacao_ausente":
        return {"genitor1_nome": "", "genitor1_municipio": "", "genitor1_uf": ""}
    if tipo == "horario_invalido":
        return {"horario_nascimento": rng.choice(["25:45 horas", "06:75 horas", "31:10 horas"])}
    if tipo == "dnv_formato_invalido":
        d = v["numero_dnv"]
        return {"numero_dnv": d[:4] + d[5:9]}
    raise ValueError(tipo)


def inserir_erro(origem: Path, destino: Path, trocas: dict[str, str]) -> None:
    lidos = ler_certidao_eletronica(origem)["valores"]
    shutil.rmtree(destino, ignore_errors=True) if destino.is_dir() else None
    with fitz.open(origem) as doc:
        pagina = doc[0]
        novos = []
        for campo, texto in trocas.items():
            bbox = lidos[campo]["bbox"]
            if isinstance(texto, tuple):  # (trecho antigo, trecho novo): troca só a linha que tem o trecho
                antigo, novo = texto
                linha = next(sp for b in pagina.get_text("dict")["blocks"] for l in b.get("lines", [])
                             for sp in l["spans"] if antigo in sp["text"] and fitz.Rect(sp["bbox"]).intersects(fitz.Rect(bbox)))
                bbox, texto = linha["bbox"], linha["text"].strip().replace(antigo, novo, 1)
            r = fitz.Rect(bbox)
            # área um pouco menor que o valor, para não apagar o rótulo colado em cima
            pagina.add_redact_annot(fitz.Rect(r.x0, r.y0 + 3, r.x1, r.y1 - 3), fill=(1, 1, 1))
            novos.append((r, texto))
        pagina.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_NONE)
        for r, texto in novos:
            if texto:
                tam = 12 if r.height > 14 else 7.5
                largura = fitz.get_text_length(texto, fontname="hebo", fontsize=tam)
                x = r.x0 if tam < 10 else (r.x0 + r.x1 - largura) / 2  # nome/matrícula são centralizados
                pagina.insert_text((x, r.y1 - (3.2 if tam > 10 else 2.3)), texto, fontname="hebo", fontsize=tam)
        destino.parent.mkdir(parents=True, exist_ok=True)
        doc.save(destino)


def conferir(pdf: Path, tipo: str) -> dict:
    valores = {k: x["texto"] for k, x in ler_certidao_eletronica(pdf, tipo)["valores"].items()}
    return resumo(TIPOS[tipo].verificar(valores))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pasta")
    ap.add_argument("--por-tipo", type=int, default=5)
    ap.add_argument("--semente", type=int, default=11)
    ap.add_argument("--tipo", default="certidao_nascimento", choices=sorted(TIPOS))
    args = ap.parse_args()
    esperado = TIPOS[args.tipo].esperado | EXTRAS.get(args.tipo, {})
    saida = TIPOS[args.tipo].pasta / "reais_com_erros"
    pdfs = sorted(Path(args.pasta).glob("*.pdf"))
    if not pdfs:
        print("Nenhum PDF na pasta"); return 1

    validas, reprovadas = 0, []
    for pdf in pdfs:
        res = conferir(pdf, args.tipo)
        if res["valido"]:
            validas += 1
        else:
            reprovadas.append((pdf.name, res["erros"][0]["mensagem"]))
    print(f"Certidões reais originais: {validas}/{len(pdfs)} aprovadas")
    motivos: dict[str, int] = {}
    for nome, msg in reprovadas:
        chave = re.sub(r"\d", "#", msg)[:70]
        motivos[chave] = motivos.get(chave, 0) + 1
    for msg, n in sorted(motivos.items(), key=lambda x: -x[1]):
        print(f"   {n:3d} reprovada(s) por: {msg}")

    nomes_reprovadas = {nome for nome, _ in reprovadas}
    rng = random.Random(args.semente)
    gabarito, achados, motivo_certo, falhas = [], 0, 0, []
    valores = {pdf: {k: x["texto"] for k, x in ler_certidao_eletronica(pdf, args.tipo)["valores"].items()} for pdf in pdfs}
    for tipo in esperado:
        if args.tipo == "certidao_nascimento":
            escolhidos = [(pdf, _trocas(tipo, valores[pdf], rng)) for pdf in rng.sample(pdfs, args.por_tipo)]
        else:
            trocar = _trocas_casamento if args.tipo == "certidao_casamento" else _trocas_obito
            # o erro proposital vai para certidões que estavam aprovadas: assim só ele pode reprovar a cópia
            base = [pdf for pdf in pdfs if pdf.name not in nomes_reprovadas] or pdfs
            candidatos = [(pdf, t) for pdf in base if (t := trocar(tipo, valores[pdf], random.Random(pdf.name)))]
            if not candidatos:
                print(f"   (sem certidões que sirvam para o erro {tipo})")
            escolhidos = rng.sample(candidatos, min(args.por_tipo, len(candidatos)))
        for pdf, trocas in escolhidos:
            destino = saida / f"{tipo}__{pdf.name}"
            inserir_erro(pdf, destino, trocas)
            res = conferir(destino, args.tipo)
            regra, campo = esperado[tipo]
            certo = any(e["regra"] == regra and campo in e["campos"] for e in res["erros"])
            achados += not res["valido"]
            motivo_certo += certo
            if not certo:
                falhas.append((destino.name, [e["mensagem"] for e in res["erros"]]))
            gabarito.append({"arquivo": destino.name, "origem": pdf.name, "erro": tipo, "trocas": trocas,
                             "encontrado": not res["valido"], "motivo_certo": certo})
    (saida / "gabarito.json").write_text(json.dumps(gabarito, ensure_ascii=False, indent=2), encoding="utf-8")
    total = len(gabarito)
    print(f"Cópias com erro proposital:  {achados}/{total} encontradas")
    print(f"   ...com o motivo certo:     {motivo_certo}/{total}")
    for nome, msgs in falhas:
        print(f"   falhou: {nome}: {msgs}")
    print(f"Cópias guardadas em {saida.relative_to(RAIZ)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
