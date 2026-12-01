"""Injeção controlada de erros em documentos sintéticos (POC de validação).

O modelo ativa a injeção com uma chave no mapeamento:

    "error_injection": {"enabled": true, "rate": 0.2, "types": ["cpf_invalido", ...]}

`rate` é a fração dos documentos do lote que recebe exatamente um erro. Os demais
saem corretos. Cada erro altera um ou mais campos antes da renderização, e o
gabarito (JSON do documento e dataset.json) registra o tipo, os campos e o valor
correto que foi substituído.
"""
from __future__ import annotations

import random
import re
from datetime import date, timedelta

from src.semantic.data import REGION_BY_UF, UF_VALUES

MONTHS = ("janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto",
          "setembro", "outubro", "novembro", "dezembro")

# Tipo de erro -> (descrição legível, campos obrigatórios no modelo)
ERROR_TYPES: dict[str, tuple[str, tuple[str, ...]]] = {
    "cpf_invalido": ("CPF com dígito verificador inválido", ("cpf",)),
    "nome_ausente": ("Nome não preenchido", ("nome",)),
    "data_obito_inexistente": ("Data do falecimento inexistente no calendário",
                               ("dia_obito", "mes_obito", "data_obito_extenso")),
    "registro_antes_obito": ("Data de registro anterior à data do falecimento",
                             ("dia_registro", "mes_registro", "ano_registro", "data_registro_extenso")),
    "nascimento_apos_obito": ("Data de nascimento posterior à data do falecimento",
                              ("dia_nascimento", "mes_nascimento", "ano_nascimento")),
    "idade_incoerente": ("Idade não corresponde às datas de nascimento e falecimento", ("idade",)),
    "uf_municipio_incoerente": ("UF não corresponde ao município de falecimento",
                                ("uf_falecimento", "municipio_falecimento")),
    "matricula_dv_invalido": ("Matrícula com dígito verificador inválido", ("matricula",)),
    "data_extenso_divergente": ("Data do falecimento por extenso diverge da data numérica",
                                ("data_obito_extenso", "dia_obito")),
    # --- Certidão de Nascimento (Provimento CNJ 182/2024, Anexo IV) ---
    "data_nascimento_inexistente": ("Data de nascimento inexistente no calendário",
                                    ("dia_nascimento", "mes_nascimento", "data_nascimento_extenso")),
    "registro_antes_nascimento": ("Data de registro anterior à data de nascimento", ("data_registro_extenso",)),
    "nascimento_extenso_divergente": ("Data de nascimento por extenso diverge da data numérica",
                                      ("data_nascimento_extenso", "dia_nascimento")),
    "uf_municipio_nascimento_incoerente": ("UF não corresponde ao município de nascimento",
                                           ("uf_nascimento", "municipio_nascimento")),
    "filiacao_ausente": ("Nenhum genitor informado na filiação", ("genitor1_nome", "genitor2_nome")),
    "horario_invalido": ("Horário de nascimento inexistente", ("horario_nascimento",)),
    "dnv_formato_invalido": ("Número da DNV com quantidade errada de algarismos", ("numero_dnv",)),
    # --- Certidão de Casamento (Provimento CNJ 182/2024, Anexo V) ---
    "data_celebracao_inexistente": ("Data da celebração inexistente no calendário",
                                    ("dia_celebracao", "mes_celebracao", "data_celebracao_extenso")),
    "registro_antes_celebracao": ("Data de registro anterior à data da celebração",
                                  ("dia_registro", "mes_registro", "ano_registro", "data_registro_extenso")),
    "nascimento_apos_celebracao": ("Data de nascimento do 1º cônjuge posterior à celebração",
                                   ("conjuge1_dia_nascimento", "conjuge1_mes_nascimento", "conjuge1_ano_nascimento")),
    "celebracao_extenso_divergente": ("Data da celebração por extenso diverge da data numérica",
                                      ("data_celebracao_extenso", "dia_celebracao")),
    "estado_civil_impedido": ("2º cônjuge ainda casado(a) ou só separado(a) judicialmente", ("conjuge2_estado_civil",)),
}

# Mesmo tipo de erro com outros campos noutro modelo (casamento: dois cônjuges)
ALTERNATIVE_FIELDS: dict[str, tuple[str, ...]] = {
    "cpf_invalido": ("conjuge2_cpf",),
    "nome_ausente": ("conjuge1_nome",),
    "uf_municipio_incoerente": ("conjuge1_uf", "conjuge1_municipio"),
}


def _fields(name: str, selected_ids: set[str]) -> tuple[str, ...] | None:
    for fields in (ERROR_TYPES[name][1], ALTERNATIVE_FIELDS.get(name)):
        if fields and all(field in selected_ids for field in fields):
            return fields
    return None


def config(field_map: dict) -> dict | None:
    raw = field_map.get("error_injection")
    if not isinstance(raw, dict) or not raw.get("enabled"):
        return None
    rate = float(raw.get("rate", 0.2))
    if not 0 <= rate <= 1:
        raise ValueError("error_injection.rate deve estar entre 0 e 1")
    types = list(raw.get("types") or ERROR_TYPES)
    unknown = [name for name in types if name not in ERROR_TYPES]
    if unknown:
        raise ValueError(f"Tipos de erro desconhecidos: {', '.join(unknown)}")
    return {"rate": rate, "types": types}


def available_types(cfg: dict, selected_ids: set[str]) -> list[str]:
    return [name for name in cfg["types"] if _fields(name, selected_ids)]


def assign(cfg: dict, selected_ids: set[str], count: int, seed: int) -> dict[int, str]:
    """Sorteia quais documentos (índice 1..count) recebem erro e de que tipo.

    Os tipos são distribuídos em rodízio para que todos apareçam no lote.
    Usa um gerador próprio para não alterar os dados dos documentos corretos.
    """
    types = available_types(cfg, selected_ids)
    if not types:
        return {}
    rng = random.Random(f"error-injection-{seed}")
    total = round(cfg["rate"] * count)
    indices = sorted(rng.sample(range(1, count + 1), total))
    order = [types[i % len(types)] for i in range(total)]
    rng.shuffle(order)
    return dict(zip(indices, order))


def _two(value: int) -> str:
    return f"{value:02d}"


def _extenso(day: int, month: int, year: int) -> str:
    return f"{day:02d} de {MONTHS[month - 1]} de {year}"


def _date(snapshot: dict, key: str) -> date:
    return date.fromisoformat(str(snapshot[key]))


def _format_cpf(digits: str) -> str:
    return f"{digits[:3]}.{digits[3:6]}.{digits[6:9]}-{digits[9:]}"


def _format_mask(digits: str, mask: str) -> str:
    out, position = [], 0
    for char in mask:
        if char == "#":
            out.append(digits[position])
            position += 1
        else:
            out.append(char)
    return "".join(out)


MATRICULA_MASK = "######.##.##.####.#.#####.###.#######-##"


def _first(snapshot: dict, *keys: str):
    """Mesmo erro em documentos diferentes: o valor vem de chaves diferentes (falecido, recém-nascido...)."""
    for key in keys:
        if snapshot.get(key) not in (None, ""):
            return snapshot[key]
    raise KeyError(keys[0])


def build(error_type: str, snapshot: dict, seed: int) -> tuple[dict[str, str], dict]:
    """Retorna (valores que substituem os corretos, por campo; registro do gabarito)."""
    rng = random.Random(f"error-build-{seed}-{error_type}")
    overrides: dict[str, str] = {}
    detail = ""
    casamento = "marriage.date" in snapshot
    fields = ERROR_TYPES[error_type][1]
    if error_type == "cpf_invalido":
        digits = re.sub(r"\D", "", str(_first(snapshot, "deceased.cpf", "newborn.cpf", "spouse2.cpf")))
        last = (int(digits[-1]) + rng.randint(1, 9)) % 10
        overrides["conjuge2_cpf" if casamento else "cpf"] = _format_cpf(digits[:-1] + str(last))
    elif error_type == "nome_ausente":
        overrides["conjuge1_nome" if casamento else "nome"] = ""
    elif error_type == "data_obito_inexistente":
        year = _date(snapshot, "death.date").year
        day, month = rng.choice([(30, 2), (31, 2), (31, 4), (31, 6), (31, 9), (31, 11)])
        overrides.update(dia_obito=_two(day), mes_obito=_two(month), data_obito_extenso=_extenso(day, month, year))
    elif error_type == "registro_antes_obito":
        new = _date(snapshot, "death.date") - timedelta(days=rng.randint(1, 120))
        overrides.update(dia_registro=_two(new.day), mes_registro=_two(new.month), ano_registro=str(new.year),
                         data_registro_extenso=_extenso(new.day, new.month, new.year))
    elif error_type == "nascimento_apos_obito":
        new = _date(snapshot, "death.date") + timedelta(days=rng.randint(30, 3650))
        overrides.update(dia_nascimento=_two(new.day), mes_nascimento=_two(new.month), ano_nascimento=str(new.year))
    elif error_type == "idade_incoerente":
        age = int(snapshot["deceased.age"])
        delta = rng.choice([-1, 1]) * rng.randint(3, 15)
        if age + delta < 0:
            delta = abs(delta)
        overrides["idade"] = str(age + delta)
    elif error_type == "uf_municipio_incoerente" and casamento:
        uf = str(snapshot["spouse1.naturalidade.uf"])
        choices = [item for item in UF_VALUES if REGION_BY_UF[item] != REGION_BY_UF.get(uf)]
        overrides["conjuge1_uf"] = rng.choice(choices)
        detail = f"município {snapshot['spouse1.naturalidade.municipality']} pertence a {uf}"
    elif error_type == "uf_municipio_incoerente":
        uf = str(snapshot["death.place.uf"])
        choices = [item for item in UF_VALUES if REGION_BY_UF[item] != REGION_BY_UF.get(uf)]
        overrides["uf_falecimento"] = rng.choice(choices)
        detail = f"município {snapshot['death.place.municipality']} pertence a {uf}"
    elif error_type == "matricula_dv_invalido":
        digits = re.sub(r"\D", "", str(_first(snapshot, "death_registration.matricula", "registration.matricula",
                                                "marriage_registration.matricula")))
        dv = (int(digits[-2:]) + rng.randint(1, 99)) % 100
        overrides["matricula"] = _format_mask(digits[:-2] + f"{dv:02d}", MATRICULA_MASK)
    elif error_type == "data_extenso_divergente":
        real = _date(snapshot, "death.date")
        shifted = real + timedelta(days=rng.choice([-1, 1]) * rng.randint(1, 9))
        overrides["data_obito_extenso"] = _extenso(shifted.day, shifted.month, shifted.year)
    elif error_type == "data_nascimento_inexistente":
        year = _date(snapshot, "birth.date").year
        day, month = rng.choice([(30, 2), (31, 2), (31, 4), (31, 6), (31, 9), (31, 11)])
        overrides.update(dia_nascimento=_two(day), mes_nascimento=_two(month),
                         data_nascimento_extenso=_extenso(day, month, year))
    elif error_type == "registro_antes_nascimento":
        new = _date(snapshot, "birth.date") - timedelta(days=rng.randint(1, 60))
        overrides["data_registro_extenso"] = _extenso(new.day, new.month, new.year)
    elif error_type == "nascimento_extenso_divergente":
        real = _date(snapshot, "birth.date")
        shifted = real + timedelta(days=rng.choice([-1, 1]) * rng.randint(1, 9))
        overrides["data_nascimento_extenso"] = _extenso(shifted.day, shifted.month, shifted.year)
    elif error_type == "uf_municipio_nascimento_incoerente":
        uf = str(snapshot["birth.place.uf"])
        choices = [item for item in UF_VALUES if REGION_BY_UF[item] != REGION_BY_UF.get(uf)]
        overrides["uf_nascimento"] = rng.choice(choices)
        detail = f"município {snapshot['birth.place.municipality']} pertence a {uf}"
    elif error_type == "filiacao_ausente":
        for n in ("1", "2"):
            overrides.update({f"genitor{n}_nome": "", f"genitor{n}_municipio": "", f"genitor{n}_uf": "", f"avos{n}": ""})
    elif error_type == "horario_invalido":
        hour, minute = rng.choice([(rng.randint(24, 29), rng.randint(0, 59)), (rng.randint(0, 23), rng.randint(60, 89))])
        overrides["horario_nascimento"] = f"{hour:02d}:{minute:02d}"
    elif error_type == "dnv_formato_invalido":
        digits = str(snapshot["registration.dnv_number"])
        short = digits[:2] + digits[3:10] + digits[10:]  # um algarismo a menos no meio
        overrides["numero_dnv"] = f"{short[:2]}-{short[2:9]}-{short[9:]}"
    elif error_type == "data_celebracao_inexistente":
        year = _date(snapshot, "marriage.date").year
        day, month = rng.choice([(30, 2), (31, 2), (31, 4), (31, 6), (31, 9), (31, 11)])
        overrides.update(dia_celebracao=_two(day), mes_celebracao=_two(month),
                         data_celebracao_extenso=_extenso(day, month, year))
    elif error_type == "registro_antes_celebracao":
        new = _date(snapshot, "marriage.date") - timedelta(days=rng.randint(1, 120))
        overrides.update(dia_registro=_two(new.day), mes_registro=_two(new.month), ano_registro=str(new.year),
                         data_registro_extenso=_extenso(new.day, new.month, new.year))
    elif error_type == "nascimento_apos_celebracao":
        new = _date(snapshot, "marriage.date") + timedelta(days=rng.randint(30, 3650))
        overrides.update(conjuge1_dia_nascimento=_two(new.day), conjuge1_mes_nascimento=_two(new.month),
                         conjuge1_ano_nascimento=str(new.year))
    elif error_type == "celebracao_extenso_divergente":
        real = _date(snapshot, "marriage.date")
        shifted = real + timedelta(days=rng.choice([-1, 1]) * rng.randint(1, 9))
        overrides["data_celebracao_extenso"] = _extenso(shifted.day, shifted.month, shifted.year)
    elif error_type == "estado_civil_impedido":
        overrides["conjuge2_estado_civil"] = rng.choice(["CASADO(A)", "SEPARADO(A) JUDICIALMENTE"])
    else:
        raise ValueError(f"Tipo de erro desconhecido: {error_type}")
    if casamento and error_type in ALTERNATIVE_FIELDS:
        fields = ALTERNATIVE_FIELDS[error_type]
    report = {"type": error_type, "description": ERROR_TYPES[error_type][0],
              "fields": list(fields), "changed_fields": sorted(overrides),
              **({"detail": detail} if detail else {})}
    return overrides, report
