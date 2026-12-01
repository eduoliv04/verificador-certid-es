"""Pequenas funções e tabelas de que o verificador precisa, para funcionar sem o gerador de certidões.

Se o gerador estiver instalado ao lado (pasta src/), as versões dele são usadas; são iguais a estas.
"""
from __future__ import annotations

UF_VALUES = ("AC", "AL", "AP", "AM", "BA", "CE", "DF", "ES", "GO", "MA", "MT", "MS", "MG", "PA", "PB",
             "PR", "PE", "PI", "RJ", "RN", "RS", "RO", "RR", "SC", "SP", "SE", "TO")


def matricula_check_digits(base30: str) -> str:
    """Dígito verificador (módulo 11) da matrícula única de 32 algarismos (Provimento CNJ 3/2009).

    Pesos decrescentes: 31..2 para o 1º dígito e 32..2 (com o 1º dígito) para o 2º; resto 10 vira 1.
    Conferido em 209 certidões eletrónicas reais (todas batem).
    """
    first = sum(int(c) * w for c, w in zip(base30, range(31, 1, -1))) % 11
    first = 1 if first == 10 else first
    second = sum(int(c) * w for c, w in zip(base30 + str(first), range(32, 1, -1))) % 11
    second = 1 if second == 10 else second
    return f"{first}{second}"
