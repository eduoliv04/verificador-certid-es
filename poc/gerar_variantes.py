"""Gera um lote pequeno de certidões de óbito para cada variação de aparência do OCRSD.

Uso: python -m poc.gerar_variantes [--quantidade 10]
Cria documents/certidao_obito_erros/variantes/<variação>/ (PDFs + JSON + dataset.json).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from poc.documentos import TIPOS
from src.synthetic_dataset import generate_dataset

MODELO = Path("documents/certidao_obito_erros")
# nome -> (fonte, filtro de "escaneado" ou None)
VARIANTES = {
    "helvetica_azul": ("caveat", None),       # sem fonte digitada => Helvetica azul (padrão do --printed)
    "courier_preto": ("courier_prime", None),
    "arimo_preto": ("arimo", None),
    "tinos_preto": ("tinos", None),
    "escaneado_leve": ("caveat", "light"),
    "escaneado_medio": ("caveat", "medium"),
    "escaneado_forte": ("caveat", "strong"),
    "courier_escaneado_forte": ("courier_prime", "strong"),
    "tinos_escaneado_medio": ("tinos", "medium"),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quantidade", type=int, default=10)
    parser.add_argument("--so", nargs="*", help="gerar só estas variações")
    parser.add_argument("--pasta", default="variantes", help="subpasta de destino dentro do modelo")
    parser.add_argument("--semente", type=int, default=3000, help="semente inicial (mude para ter documentos novos)")
    parser.add_argument("--tipo", default="certidao_obito", choices=sorted(TIPOS))
    args = parser.parse_args()
    MODELO = TIPOS[args.tipo].pasta
    info = json.loads((MODELO / "modelo.json").read_text(encoding="utf-8"))
    mapping_path = MODELO / "mappings" / f"{info['active_mapping']}.json"
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    campos = {f["field_id"] for f in mapping["fields"] if not f.get("unsupported_reason")}
    for n, (nome, (fonte, filtro)) in enumerate(VARIANTES.items()):
        if args.so and nome not in args.so:
            continue
        destino = MODELO / args.pasta / nome
        shutil.rmtree(destino, ignore_errors=True)
        generate_dataset(MODELO / "template.pdf", mapping_path, campos, destino, args.quantidade,
                         seed=args.semente + n, handwriting=False, text_handwriting=False, font_family=fonte,
                         realistic_filters=filtro is not None, filter_preset=filtro or "medium")
        print(f"{nome}: {args.quantidade} documentos em {destino}")


if __name__ == "__main__":
    main()
