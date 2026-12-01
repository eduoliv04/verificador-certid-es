# Extensões ao gerador de certidões sintéticas

O verificador (pasta `poc/`) funciona sozinho. Esta pasta só é precisa para **gerar novos lotes de certidões sintéticas com erros e gabarito**, usados nas experiências do relatório e no treino do modelo de escrita à mão.

O gerador usado é uma ferramenta já existente, de outro autor: [OCRSD](https://github.com/siqueiratf/ocrsd). Não é redistribuído aqui. Esta pasta contém só o que foi acrescentado ou alterado nele:

| Ficheiro | O que faz |
|---|---|
| `error_injection.py` (novo, vai para `src/`) | Injeta **um** erro proposital em 20% dos documentos e regista-o no gabarito: 9 tipos no óbito, 10 no nascimento e 9 no casamento. |
| `poc_gabarito.py` (novo, vai para `scripts/`) | Gera `gabarito.csv` com o resultado esperado por documento. |
| `alteracoes/src_semantic_generators.py.diff` | Dígito verificador real da matrícula (módulo 11, conferido em 209 certidões eletrónicas reais). |
| `alteracoes/src_synthetic_dataset.py.diff` | Liga a injeção de erros ao gerador (chave `error_injection` no mapa de campos). |
| `alteracoes/src_web_worker.py.diff` | Compatibilidade com macOS (`prctl` e limite de memória existem só em Linux). |
| `alteracoes/documents_catalogo.json.diff` | Regista os três modelos "com erros". |
| `alteracoes/Makefile.diff` | Comandos `make dataset-*-erros`, `dataset-*-manuscrito`, `poc-*` e `verificador`. |

## Como juntar

```bash
git clone https://github.com/siqueiratf/ocrsd.git
cd ocrsd
# siga o README do OCRSD para instalar o ambiente
cp ../verificador-certidoes/gerador/error_injection.py src/
cp ../verificador-certidoes/gerador/poc_gabarito.py scripts/
for f in ../verificador-certidoes/gerador/alteracoes/*.diff; do patch -p1 < "$f"; done
cp -R ../verificador-certidoes/poc .
cp -R ../verificador-certidoes/documents/certidao_*_erros documents/
```

Depois disso:

```bash
make dataset-obito-erros
make dataset-nascimento-erros
make dataset-casamento-erros
make dataset-manuscrito
make dataset-casamento-manuscrito
make poc-ler
make poc-verificar
```

Cada lote de 100 certidões sai com 80 válidas e 20 com erro, e com o gabarito em `dataset.json` e `gabarito.csv`. As sementes usadas no relatório estão no `Makefile.diff`: 2026 óbito, 2027 nascimento, 2028 casamento e 3030 manuscritas.

As alterações foram feitas sobre a versão do OCRSD disponível no início do projeto. Se uma versão mais recente não aceitar algum `.diff`, as mudanças são pequenas e podem ser aplicadas à mão.
