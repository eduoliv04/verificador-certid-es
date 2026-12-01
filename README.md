# Verificador Automático de Certidões (PoC)

Prova de conceito que recebe uma certidão de **óbito**, **nascimento** ou **casamento** (PDF ou fotografia), lê os campos e confere se estão coerentes com as regras do Provimento CNJ n.º 182/2024 (Anexos IV, V e VI) e do Código Civil. A resposta diz se a certidão é válida e, se não for, **qual é o campo errado e porquê**, com o campo marcado a vermelho na imagem.

Tudo corre no próprio computador: nenhum documento é enviado para serviços externos.

## O que verifica

| Formato da certidão | Como é lida | Tempo típico |
|---|---|---|
| Eletrónica (PDF com texto, modelo nacional) | texto do PDF, sem OCR | 0,1 s |
| Digitalizada (scanner) | OCR da página inteira (EasyOCR + OpenCV) | ~20 s |
| Fotografada (telemóvel, JPG/PNG/PDF) | encontra a folha, corrige perspetiva e luz, depois OCR | ~30 s |
| Sintética digitada (layout com mapa de campos) | OCR campo a campo | ~20–45 s |
| Sintética manuscrita | OCR + releitura com TrOCR treinado para letra à mão | ~60–70 s |

As regras são determinísticas (31 grupos): campos obrigatórios, CPF, matrícula de 32 algarismos (dígito verificador módulo 11), datas válidas e cronologia, datas por extenso iguais às numéricas, idade × datas, município × UF (lista do IBGE com 5.571 municípios), estado civil, filhos, regime de bens, livro e CNS, entre outras. Quando a leitura é incerta, o resultado é um **aviso** ("confirme este campo") e não um erro.

## Requisitos

- Python **3.11**
- Cerca de 3 GB livres para as dependências (PyTorch, EasyOCR). Na primeira execução, o EasyOCR descarrega os seus modelos (~100 MB).
- Testado num Mac M2 (macOS 13, 16 GB). Deve funcionar em Linux e Windows com as mesmas versões. Não precisa de placa gráfica.
- Opcional, só para certidões **manuscritas**: o modelo de escrita à mão treinado (`modelos/trocr-certidoes`, 1,2 GB; não incluído por causa do tamanho, ver abaixo).

## Instalação

```bash
make instalar
```

Sem `make`:

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Execução

Abrir o site do verificador:

```bash
make verificador
```

Depois abrir http://127.0.0.1:8010, arrastar um ou mais PDFs/fotos e ver o resultado. O separador **Histórico** guarda as verificações anteriores (pasta `poc_historico/`, que pode ser apagada).

Testar com os exemplos incluídos (o resultado esperado está no nome de cada ficheiro):

```bash
make testar
```

Testar com certidões eletrónicas próprias: todas devem sair válidas, e o script cria cópias com um erro proposital e confere se cada erro é apontado.

```bash
make testar-reais PASTA="caminho/para/as/certidoes" TIPO=certidao_obito
```

## Organização

```
poc/
  web.py                 site e encaminhamento (FastAPI); POST /api/verificar
  pagina.html, logo.svg  página do verificador
  leitor_digital.py      leitura do texto das certidões eletrónicas
  leitor_nacional.py     OCR da página inteira (modelo nacional, digitalizadas e fotos)
  leitor_foto.py         deteção da folha, perspetiva e luz nas fotografias
  leitor.py              OCR por mapa de campos (layout sintético) + deteção de manuscrito
  manuscrito.py          releitura com o TrOCR
  regras.py              regras comuns e da certidão de óbito
  regras_nascimento.py   regras da certidão de nascimento
  regras_casamento.py    regras da certidão de casamento
  documentos.py          tipos de documento suportados (para acrescentar um tipo novo)
  base.py                matrícula e UFs (para funcionar sem o gerador)
  dados/                 municípios do IBGE e posições dos campos do modelo nacional
  testar_exemplos.py     teste rápido com a pasta exemplos/
  testar_reais.py        teste com certidões eletrónicas + cópias com erro
  digitalizar.py, fotografar.py      simulam scanner e telemóvel a partir de certidões eletrónicas
  gerar_variantes.py, avaliar_*.py   experiências descritas no relatório (precisam do gerador)
  treinar_manuscrito.py  treino do TrOCR (precisa do gerador)
documents/certidao_*_erros/   modelos das certidões sintéticas (template + mapa de campos)
exemplos/                     8 certidões sintéticas com o resultado esperado no nome
gerador/                      extensões ao gerador de certidões sintéticas (ver gerador/LEIA-ME.md)
```

## Modelo de escrita à mão (opcional)

Sem a pasta `modelos/trocr-certidoes`, o verificador funciona em todos os formatos menos as certidões manuscritas, que podem dar falsos alarmes. O `make testar` salta-as. Há duas formas de obter o modelo:

1. Pedir a pasta ao autor (1,2 GB) e colocá-la em `modelos/trocr-certidoes/`.
2. Treiná-lo de novo (várias horas em CPU). Coloque o modelo base `microsoft/trocr-base-handwritten` em `modelos/trocr-base-handwritten/`, gere lotes manuscritos com o gerador (ver `gerador/`) e corra:

   ```bash
   .venv/bin/python -m poc.treinar_manuscrito <lote> [<lote> ...]
   ```

## Certidões de teste e privacidade

- As **certidões reais** usadas na avaliação (209 de nascimento, 164 de óbito e 143 de casamento, eletrónicas, com dados de teste) **não estão incluídas** e nunca foram publicadas. Também não se incluem as versões digitalizadas ou fotografadas feitas a partir delas.
- Os exemplos em `exemplos/` são **sintéticos**: dados inventados, gerados automaticamente.
- O site liga-se só a `127.0.0.1`. Para a demonstração, foi exposto temporariamente por um túnel (Tailscale Funnel), com histórico separado por visitante.

## Resultados principais

| Experiência | Erros encontrados | Falsos alarmes |
|---|---|---|
| Sintéticas digitadas por OCR (100 por tipo) | 20/20 em cada tipo | 0/80 em cada tipo |
| 9 aparências (fontes, scanner simulado), óbito e nascimento | 18/18 | 0/72 |
| Eletrónicas reais + cópias com 1 erro | 55/55 óbito, 50/50 nascimento, 45/45 casamento | 0 (as reprovações das originais são incoerências verdadeiras dos dados de teste) |
| Digitalizadas a partir das reais | 30/30 | 0 |
| Fotografadas (simuladas) | 21/24 | 1 em ~120 |
| Manuscritas sintéticas (30 por tipo) | 6/6 em cada tipo | 0/24 em cada tipo |

O relatório final explica estes números e as limitações, por exemplo que as fotografias são simuladas e que os dados reais têm campos de teste.
