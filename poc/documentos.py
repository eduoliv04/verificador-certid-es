"""Tipos de documento que a POC sabe verificar: modelo (template + mapeamento), regras e gabarito esperado.

Para acrescentar um tipo novo: criar o modelo em documents/<pasta>, escrever as regras
(poc/regras_<tipo>.py) e registrar aqui.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from poc import regras, regras_casamento, regras_nascimento

RAIZ = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class TipoDocumento:
    chave: str
    nome: str
    pasta: Path
    verificar: Callable
    # tipo de erro injetado -> (regra que deve apontá-lo, campo que deve aparecer)
    esperado: dict[str, tuple[str, str]]
    manual: str


TIPOS: dict[str, TipoDocumento] = {
    "certidao_obito": TipoDocumento(
        "certidao_obito", "Certidão de Óbito", RAIZ / "documents" / "certidao_obito_erros", regras.verificar,
        {"cpf_invalido": ("cpf", "cpf"), "nome_ausente": ("campo_obrigatorio", "nome"),
         "data_obito_inexistente": ("data_valida", "dia_obito"), "registro_antes_obito": ("cronologia", "dia_registro"),
         "nascimento_apos_obito": ("cronologia", "dia_nascimento"), "idade_incoerente": ("idade", "idade"),
         "uf_municipio_incoerente": ("uf_municipio", "uf_falecimento"), "matricula_dv_invalido": ("matricula", "matricula"),
         "data_extenso_divergente": ("extenso", "data_obito_extenso")},
        "Provimento CNJ nº 182/2024, Anexo VI"),
    "certidao_nascimento": TipoDocumento(
        "certidao_nascimento", "Certidão de Nascimento", RAIZ / "documents" / "certidao_nascimento_erros",
        regras_nascimento.verificar,
        {"cpf_invalido": ("cpf", "cpf"), "nome_ausente": ("campo_obrigatorio", "nome"),
         "matricula_dv_invalido": ("matricula", "matricula"),
         "data_nascimento_inexistente": ("data_valida", "dia_nascimento"),
         "registro_antes_nascimento": ("cronologia", "data_registro_extenso"),
         "nascimento_extenso_divergente": ("extenso", "data_nascimento_extenso"),
         "uf_municipio_nascimento_incoerente": ("uf_municipio", "uf_nascimento"),
         "filiacao_ausente": ("filiacao", "genitor1_nome"), "horario_invalido": ("horario", "horario_nascimento"),
         "dnv_formato_invalido": ("dnv", "numero_dnv")},
        "Provimento CNJ nº 182/2024, Anexo IV"),
    "certidao_casamento": TipoDocumento(
        "certidao_casamento", "Certidão de Casamento", RAIZ / "documents" / "certidao_casamento_erros",
        regras_casamento.verificar,
        {"cpf_invalido": ("cpf", "conjuge2_cpf"), "nome_ausente": ("campo_obrigatorio", "conjuge1_nome"),
         "matricula_dv_invalido": ("matricula", "matricula"),
         "data_celebracao_inexistente": ("data_valida", "dia_celebracao"),
         "registro_antes_celebracao": ("cronologia", "dia_registro"),
         "nascimento_apos_celebracao": ("cronologia", "conjuge1_ano_nascimento"),
         "celebracao_extenso_divergente": ("extenso", "data_celebracao_extenso"),
         "uf_municipio_incoerente": ("uf_municipio", "conjuge1_uf"),
         "estado_civil_impedido": ("estado_civil", "conjuge2_estado_civil")},
        "Provimento CNJ nº 182/2024, Anexo V"),
}


def tipo(chave: str) -> TipoDocumento:
    return TIPOS[chave]
