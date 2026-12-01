# Verificador de certidões — comandos principais.  Ver README.md.
PYTHON ?= python3.11
VENV   ?= .venv
PY      = $(VENV)/bin/python
PORTA  ?= 8010

.PHONY: instalar verificador testar testar-reais

instalar:            ## cria o ambiente e instala as dependências
	$(PYTHON) -m venv $(VENV)
	$(VENV)/bin/pip install --upgrade pip
	$(VENV)/bin/pip install -r requirements.txt

verificador:         ## abre o site em http://127.0.0.1:8010
	@echo 'Verificador em http://127.0.0.1:$(PORTA)  (Ctrl+C para encerrar)'
	$(PY) -W ignore -m uvicorn poc.web:app --host 127.0.0.1 --port $(PORTA)

testar:              ## passa os exemplos/ pelo verificador e compara com o esperado
	$(PY) -W ignore -m poc.testar_exemplos

testar-reais:        ## certidões eletrónicas próprias: make testar-reais PASTA=... TIPO=certidao_obito
	$(PY) -W ignore -m poc.testar_reais "$(PASTA)" --tipo $(TIPO)
