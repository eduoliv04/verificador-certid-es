"""Tela de verificação: envia uma certidão (PDF) e mostra se está válida e quais erros tem.

Inicie com `make verificador` e abra http://127.0.0.1:8010
"""
from __future__ import annotations

import base64
import contextvars
import json
import os
import re
import tempfile
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import cv2
import fitz
import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from poc.documentos import TIPOS
from poc.leitor import _reader, carregar_modelo, identificar_tipo, ler_tinta, preparar_imagem, renderizar
from poc.leitor_nacional import eh_pdf_de_foto, ler_certidao_nacional
from poc.leitor_digital import (ROTULOS, ROTULOS_CAMPOS, eh_certidao_eletronica, eh_transcricao,
                                ler_certidao_eletronica, tipo_eletronico)
from poc.regras import rebaixar_incertos, resumo

RAIZ = Path(__file__).resolve().parent.parent
# tipo de documento -> modelo (template + mapeamento) já carregado
# modelo para leitura por OCR (digitalizadas); o casamento por enquanto só é lido no PDF eletrônico
MODELOS = {chave: carregar_modelo(t.pasta) for chave, t in TIPOS.items() if (t.pasta / "modelo.json").exists()}
NOMES_TIPO = {"certidao_obito": "Certidão de Óbito", "certidao_nascimento": "Certidão de Nascimento",
              "certidao_casamento": "Certidão de Casamento", "desconhecido": "Documento não reconhecido"}
LIMITE_BYTES = 20 * 1024 * 1024
HISTORICO = RAIZ / "poc_historico"
HISTORICO.mkdir(exist_ok=True)
_lock = threading.Lock()
_visitante_atual: contextvars.ContextVar[str | None] = contextvars.ContextVar("visitante", default=None)
_espera: list[str] = []  # pedidos à espera do leitor (por ordem de chegada)
LADO_MAXIMO = 4000  # fotos maiores (telemóveis de 48 MP) são reduzidas antes da leitura
MIN_TEXTOS = 20  # certidões de teste: 68 ou mais blocos de texto; selfies e paisagens: 0 a 4
NAO_E_CERTIDAO = ("Isto não parece uma certidão. O verificador lê certidões de nascimento, casamento e óbito "
                  "(PDF do cartório, digitalização ou foto da folha). Se for uma certidão, tire outra foto com a "
                  "folha inteira, bem iluminada e sem tremer.")


def _visitante(request: Request) -> str | None:
    """None = uso no próprio computador (vê todo o histórico). Quem entra pela internet (Tailscale Funnel)
    tem um identificador aleatório criado pelo navegador e só vê as próprias verificações."""
    h = request.headers
    if "tailscale-funnel-request" not in h and "x-forwarded-for" not in h:
        return None
    ident = h.get("x-visitante", "")
    return ident if re.fullmatch(r"[0-9a-f-]{8,64}", ident) else "anonimo"


def _guardar(resultado: dict) -> dict:
    visitante = _visitante_atual.get()
    agora = datetime.now()
    ident = f"{agora:%Y%m%d%H%M%S}-{uuid.uuid4().hex[:6]}"
    resultado = {"id": ident, "data_hora": agora.isoformat(timespec="seconds"), **resultado}
    if visitante:
        resultado["visitante"] = visitante
    (HISTORICO / f"{ident}.json").write_text(json.dumps(resultado, ensure_ascii=False), encoding="utf-8")
    resultado.pop("visitante", None)
    return resultado


def _resumo_hist(r: dict) -> dict:
    return {k: r.get(k) for k in ("id", "data_hora", "arquivo", "tipo_nome", "suportado", "valido", "segundos")} | {
        "n_erros": len(r.get("erros") or []), "primeiro_erro": (r.get("erros") or [{}])[0].get("mensagem", "")}

app = FastAPI(title="Verificador de Certidões (POC)", docs_url=None, redoc_url=None)


@app.on_event("startup")
def _aquecer() -> None:
    # carrega o leitor OCR em segundo plano para a primeira verificação ser mais rápida
    threading.Thread(target=_reader, daemon=True).start()


@app.get("/")
def pagina():
    return FileResponse(Path(__file__).with_name("pagina.html"), media_type="text/html")


def _imagem_marcada(pagina, modelo, campos_erro: set[str], campos_lidos: set[str]) -> str:
    escala = 110 / modelo.dpi
    caixas = {c["field_id"]: c["bbox"] for c in modelo.mapping["fields"]}
    img = cv2.resize(pagina, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    for fid in campos_lidos:
        x1, y1, x2, y2 = (int(v * escala) for v in caixas[fid])
        cor, espessura = ((40, 40, 220), 3) if fid in campos_erro else ((90, 170, 60), 1)
        cv2.rectangle(img, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), cor, espessura)
    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return "data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode()


def _imagem_digital(pdf: Path, caixas: dict, campos_erro: set[str], angulo: float = 0.0) -> str:
    dpi = 110
    escala = dpi / 72
    img = renderizar(pdf, dpi)
    if angulo:  # digitalizada: mostra a página endireitada, no mesmo sistema das caixas lidas
        h, w = img.shape[:2]
        img = cv2.warpAffine(img, cv2.getRotationMatrix2D((w / 2, h / 2), angulo, 1.0), (w, h),
                             borderMode=cv2.BORDER_REPLICATE)
    for fid, bbox in caixas.items():
        if not bbox:
            continue
        x1, y1, x2, y2 = (int(v * escala) for v in bbox)
        cor, espessura = ((40, 40, 220), 3) if fid in campos_erro else ((90, 170, 60), 1)
        cv2.rectangle(img, (x1 - 3, y1 - 2), (x2 + 3, y2 + 2), cor, espessura)
    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return "data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode()


def _imagem_lida(cinza: np.ndarray, caixas: dict, campos_erro: set[str], fonte_dpi: int) -> str:
    """Página como o leitor a viu (endireitada; numa foto, já recortada e desentortada), com as caixas lidas."""
    dpi = 110
    escala = dpi / 72
    img = cv2.cvtColor(cv2.resize(cinza, None, fx=dpi / fonte_dpi, fy=dpi / fonte_dpi, interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    for fid, bbox in caixas.items():
        if not bbox:
            continue
        x1, y1, x2, y2 = (int(v * escala) for v in bbox)
        cor, espessura = ((40, 40, 220), 3) if fid in campos_erro else ((90, 170, 60), 1)
        cv2.rectangle(img, (x1 - 3, y1 - 2), (x2 + 3, y2 + 2), cor, espessura)
    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return "data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode()


def _imagem_para_pdf(dados: bytes) -> bytes | None:
    """Foto (JPG/PNG/WEBP) -> PDF de uma página com a foto. Fotos enormes são reduzidas e a rotação
    gravada pelo telemóvel (EXIF) é aplicada; o que não for imagem devolve None."""
    img = cv2.imdecode(np.frombuffer(dados, np.uint8), cv2.IMREAD_COLOR)
    if img is None or min(img.shape[:2]) < 32:
        return None
    if max(img.shape[:2]) > LADO_MAXIMO:
        z = LADO_MAXIMO / max(img.shape[:2])
        img = cv2.resize(img, None, fx=z, fy=z, interpolation=cv2.INTER_AREA)
        dados = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
    try:
        with fitz.open(stream=dados) as doc:
            if doc.is_pdf:
                return None
            return doc.convert_to_pdf()
    except Exception:
        try:  # formato que o fitz não abre: converte para JPG
            with fitz.open(stream=cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()) as doc:
                return doc.convert_to_pdf()
        except Exception:
            return None


def _tem_texto(pdf: Path) -> bool:
    """Teste rápido (~1 s): uma certidão tem dezenas de blocos de texto; uma selfie ou paisagem quase nenhum."""
    with fitz.open(pdf) as doc:
        pg = doc[0]
        z = 1280 / max(pg.rect.width, pg.rect.height)
        pix = pg.get_pixmap(matrix=fitz.Matrix(z, z), colorspace=fitz.csGRAY)
    cinza = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
    horizontais, livres = _reader().detect(cinza)
    return len(horizontais[0]) + len(livres[0]) >= MIN_TEXTOS


def _verificar_eletronica(pdf: Path, nome: str, inicio: float) -> dict:
    """Certidão eletrônica (texto digital): lê direto do PDF, sem OCR."""
    chave = tipo_eletronico(pdf)
    if chave not in ROTULOS or chave not in TIPOS:
        suportadas = " e ".join(TIPOS[c].nome for c in ROTULOS if c in TIPOS)
        return _guardar({"arquivo": nome, "tipo": chave, "tipo_nome": NOMES_TIPO.get(chave, chave) + " (eletrônica)",
                         "suportado": False, "segundos": round(time.time() - inicio, 1),
                         "mensagem": f"Por enquanto, das certidões eletrônicas, só são verificadas: {suportadas}."})
    tipo = TIPOS[chave]
    lidos = ler_certidao_eletronica(pdf, chave)["valores"]
    valores = {k: v["texto"] for k, v in lidos.items()}
    res = resumo(tipo.verificar(valores, transcricao=eh_transcricao(pdf)))
    campos_erro = {c for e in res["erros"] for c in e["campos"]}
    campos = [{"id": fid, "rotulo": ROTULOS_CAMPOS[chave].get(fid, fid), "valor": info["texto"], "confianca": 1.0,
               "status": "erro" if fid in campos_erro else ("vazio" if not info["texto"] else "ok")}
              for fid, info in lidos.items()]
    imagem = _imagem_digital(pdf, {fid: info["bbox"] for fid, info in lidos.items() if info.get("pagina", 0) == 0}, campos_erro)
    nome_tipo = ("Transcrição de " + tipo.nome.lower()) if eh_transcricao(pdf) else tipo.nome
    return _guardar({"arquivo": nome, "tipo": chave, "tipo_nome": nome_tipo + " (eletrônica)", "manual": tipo.manual,
                     "suportado": True, "valido": res["valido"], "erros": res["erros"], "avisos": res["avisos"],
                     "verificacoes": [v for v in res["verificacoes"] if v["status"] == "ok"],
                     "campos": campos, "imagem": imagem, "alinhamento": {"metodo": "texto digital do PDF"},
                     "segundos": round(time.time() - inicio, 1)})


def _verificar_nacional(pdf: Path, nome: str, inicio: float) -> dict:
    """Certidão do modelo nacional digitalizada (sem texto digital): OCR da página inteira."""
    lido = ler_certidao_nacional(pdf)
    chave = lido["tipo"]
    if chave not in TIPOS:
        return _guardar({"arquivo": nome, "tipo": chave, "tipo_nome": NOMES_TIPO.get(chave, chave),
                         "suportado": False, "segundos": round(time.time() - inicio, 1),
                         "mensagem": NAO_E_CERTIDAO})
    if not lido.get("legivel", True):
        o_que = "a foto" if lido.get("foto") else "a digitalização"
        return _guardar({"arquivo": nome, "tipo": chave, "tipo_nome": TIPOS[chave].nome, "suportado": False,
                         "segundos": round(time.time() - inicio, 1),
                         "mensagem": f"Não foi possível ler {o_que} com segurança (imagem tremida, desfocada ou escura: "
                                     f"só {round(100 * lido['qualidade'])}% dos rótulos do formulário foram reconhecidos). "
                                     "Tire outra foto, com a folha inteira, bem iluminada e sem tremer."})
    tipo = TIPOS[chave]
    lidos = lido["valores"]
    valores = {k: v["texto"] for k, v in lidos.items()}
    res = resumo(rebaixar_incertos(tipo.verificar(valores, transcricao=lido["transcricao"]), {k: v["confianca"] for k, v in lidos.items()}))
    campos_erro = {c for e in res["erros"] for c in e["campos"]}
    campos = [{"id": fid, "rotulo": ROTULOS_CAMPOS[chave].get(fid, fid), "valor": info["texto"],
               "confianca": info["confianca"],
               "status": "erro" if fid in campos_erro else ("vazio" if not info["texto"] else "ok")}
              for fid, info in lidos.items()]
    angulo = lido["inclinacao"][0] if lido["inclinacao"] else 0.0
    imagem = _imagem_lida(lido["imagem"], {fid: info["bbox"] for fid, info in lidos.items() if info.get("pagina", 0) == 0},
                          campos_erro, lido["dpi"])
    nome_tipo = ("Transcrição de " + tipo.nome.lower()) if lido["transcricao"] else tipo.nome
    origem = "fotografada" if lido.get("foto") else "digitalizada"
    return _guardar({"arquivo": nome, "tipo": chave, "tipo_nome": f"{nome_tipo} ({origem})", "manual": tipo.manual,
                     "suportado": True, "valido": res["valido"], "erros": res["erros"], "avisos": res["avisos"],
                     "verificacoes": [v for v in res["verificacoes"] if v["status"] == "ok"],
                     "campos": campos, "imagem": imagem,
                     "alinhamento": {"metodo": ("foto: folha recortada e desentortada, " if lido.get("foto") else "")
                                                    + "OCR da página inteira (modelo nacional)", "angulo": angulo},
                     "segundos": round(time.time() - inicio, 1)})


@app.get("/api/fila")
def fila(pedido: str = ""):
    """Quantas verificações estão à frente deste pedido (0 = já está a ser lido)."""
    return {"a_frente": _espera.index(pedido) + 1 if pedido in _espera else 0}


@app.post("/api/verificar")
def verificar_documento(request: Request, arquivo: UploadFile = File(...)):
    _visitante_atual.set(_visitante(request))
    nome = arquivo.filename or "documento.pdf"
    dados = arquivo.file.read(LIMITE_BYTES + 1)
    if len(dados) > LIMITE_BYTES:
        raise HTTPException(413, "O arquivo passa de 20 MB")
    if not dados.startswith(b"%PDF"):
        dados = _imagem_para_pdf(dados)
        if dados is None:
            raise HTTPException(422, "Envie um PDF ou uma foto (JPG/PNG)")
        foto_enviada = True
    else:
        foto_enviada = False
    inicio = time.time()
    fd, caminho = tempfile.mkstemp(suffix=".pdf")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(dados)
        pdf = Path(caminho)
        if eh_certidao_eletronica(pdf):
            return _verificar_eletronica(pdf, nome, inicio)
        pedido = request.headers.get("x-pedido", "")[:64] or uuid.uuid4().hex
        _espera.append(pedido)
        try:
            _lock.acquire()
        finally:
            _espera.remove(pedido)
        try:
            if not _tem_texto(pdf):
                return _guardar({"arquivo": nome, "tipo": "desconhecido", "tipo_nome": NOMES_TIPO["desconhecido"],
                                 "suportado": False, "segundos": round(time.time() - inicio, 1),
                                 "mensagem": NAO_E_CERTIDAO})
            if foto_enviada or eh_pdf_de_foto(pdf):
                return _verificar_nacional(pdf, nome, inicio)
            info_tipo = identificar_tipo(pdf)
            if info_tipo["nacional"]:
                return _verificar_nacional(pdf, nome, inicio)
            chave = info_tipo["tipo"]
            if chave not in MODELOS:
                suportados = " e ".join(TIPOS[c].nome for c in MODELOS)
                return _guardar({"arquivo": nome, "tipo": chave, "tipo_nome": NOMES_TIPO.get(chave, chave),
                                 "suportado": False, "segundos": round(time.time() - inicio, 1),
                                 "mensagem": f"Por enquanto, das certidões digitalizadas, só são verificadas: {suportados}."})
            tipo, modelo = TIPOS[chave], MODELOS[chave]
            pagina, tinta, alinhamento = preparar_imagem(renderizar(pdf, modelo.dpi), modelo)
            lidos = ler_tinta(tinta, modelo)
        finally:
            _lock.release()
        rotulos = {c["field_id"]: c.get("label", c["field_id"]) for c in modelo.mapping["fields"]}
        valores = {k: v["texto"] for k, v in lidos.items()}
        res = resumo(tipo.verificar(valores))
        campos_erro = {c for e in res["erros"] for c in e["campos"]}
        campos = [{"id": fid, "rotulo": rotulos.get(fid, fid), "valor": info["texto"],
                   "confianca": info["confianca"],
                   "status": "erro" if fid in campos_erro else ("vazio" if not info["texto"] else "ok")}
                  for fid, info in lidos.items()]
        imagem = _imagem_marcada(pagina, modelo, campos_erro, {c["id"] for c in campos if c["status"] != "vazio" or c["id"] in campos_erro})
    finally:
        os.unlink(caminho)
    return _guardar({"arquivo": nome, "tipo": chave, "tipo_nome": tipo.nome, "manual": tipo.manual, "suportado": True,
            "valido": res["valido"], "erros": res["erros"], "avisos": res["avisos"],
            "verificacoes": [v for v in res["verificacoes"] if v["status"] == "ok"],
            "campos": campos, "imagem": imagem, "alinhamento": alinhamento, "segundos": round(time.time() - inicio, 1)})


def _registos(visitante: str | None):
    """Registos do histórico visíveis para quem pede (no próprio computador: todos)."""
    for arquivo in sorted(HISTORICO.glob("*.json"), reverse=True):
        try:
            r = json.loads(arquivo.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if visitante is None or r.get("visitante") == visitante:
            r.pop("visitante", None)
            yield arquivo, r


@app.get("/api/historico")
def historico(request: Request):
    return [_resumo_hist(r) for _, r in _registos(_visitante(request))]


@app.get("/api/historico/{ident}")
def historico_item(ident: str, request: Request):
    if re.fullmatch(r"\d{14}-[0-9a-f]{6}", ident):
        for arquivo, r in _registos(_visitante(request)):
            if arquivo.stem == ident:
                return r
    raise HTTPException(404, "Verificação não encontrada")


@app.delete("/api/historico")
def limpar_historico(request: Request):
    for arquivo, _ in list(_registos(_visitante(request))):
        arquivo.unlink()
    return {"ok": True}


@app.get("/logo.svg")
def logo():
    return FileResponse(Path(__file__).with_name("logo.svg"), media_type="image/svg+xml")
