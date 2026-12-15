import csv
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from analise_ensaio import executar_analise
from painel import BG, CARD, CYAN, GREEN, MUTED, ORANGE, PURPLE, TEXT, atalho_janela, box, janela_aberta, label


def executar_identificacao(cap, esp, painel, janela, detectar, id_eixo, id_referencia,
                           margens, detectar_limites, aplicar_limites, intervalo_envio):
    eixo, sentido, frequencia, duracao = 0, 1, 200, 0.5
    grade = True
    pasta = Path(__file__).resolve().parent / "ensaios_identificacao"
    amostras, comandos = [], []
    trajeto = deque(maxlen=250)
    fase = None
    mensagem = f"Mantenha o ArUco {id_referencia} fixo para o diagnostico"
    inicio = prazo = ultimo_envio = 0.0
    comando = (0, 0)
    tipo = ""
    gravacao = None

    def enviar(novo):
        nonlocal comando, ultimo_envio
        instante = time.monotonic()
        if esp is not None:
            pacote = f"{novo[0]:.1f},{novo[1]:.1f}\n".encode()
            if esp.write(pacote) != len(pacote):
                raise OSError("Envio serial incompleto")
            ultimo_envio = instante
            if fase is not None:
                comandos.append((instante - inicio, *novo))
        comando = novo

    def parar():
        try:
            enviar((0, 0))
            return True
        except (OSError, ValueError):
            return False

    def finalizar(resultado):
        nonlocal fase, mensagem
        if not parar():
            resultado = f"{resultado}_falha_serial"
        fase = None
        try:
            pasta.mkdir(exist_ok=True)
            caminho = pasta / f"{gravacao}_{tipo}.csv"
            with caminho.open("x", newline="", encoding="utf-8") as arquivo:
                writer = csv.writer(arquivo)
                colunas_cantos = tuple(
                    f"{marcador}_canto{i}_{coord}_px"
                    for marcador in ("eixo", "ref") for i in range(1, 5) for coord in "xy"
                )
                writer.writerow(("evento", "t_s", "x_px", "y_px", "valido",
                                 "freq_x_hz", "freq_y_hz", "fase", "resultado",
                                 "eixo", "sentido", "frequencia_programada_hz",
                                 "duracao_programada_s", "placa",
                                 "ref_x_px", "ref_y_px", *colunas_cantos))
                linhas = [
                    ("quadro", t, x, y, int(valido), fx, fy, etapa, diagnostico)
                    for t, x, y, valido, fx, fy, etapa, diagnostico in amostras
                ]
                linhas.extend(("serial", t, "", "", "", fx, fy, "", ("",) * 18)
                              for t, fx, fy in comandos)
                for linha in sorted(linhas, key=lambda item: item[1]):
                    writer.writerow((*linha[:-1], resultado, "XY"[eixo] if tipo == "pulso" else "",
                                     sentido if tipo == "pulso" else "",
                                     frequencia if tipo == "pulso" else 0,
                                     duracao if tipo == "pulso" else 5,
                                     "Arduino Nano ESP32", *linha[-1]))
            mensagem = f"{resultado} | {caminho.name}"
            print(f"Identificacao: {resultado} | {caminho}")
        except OSError as erro:
            mensagem = f"Falha ao salvar CSV: {erro.strerror or erro}"

    # A primeira ordem do modo cancela qualquer comando anterior do controle normal.
    serial_ok = esp is not None and parar()
    saida = False
    try:
        while True:
            ok, frame = cap.read()
            tempo_quadro = time.monotonic()
            if not ok:
                saida = True
                break
            cantos, ids, _ = detectar(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            centro = referencia = None
            cantos_eixo = cantos_ref = None
            limites = (False, False, False, False)
            if ids is not None:
                cv2.aruco.drawDetectedMarkers(frame, cantos, ids)
                for pontos, marcador in zip(cantos, ids.ravel()):
                    if marcador == id_eixo:
                        cantos_eixo = pontos.reshape(4, 2)
                        centro = cantos_eixo.mean(axis=0)
                        limites = detectar_limites(pontos)
                    elif marcador == id_referencia:
                        cantos_ref = pontos.reshape(4, 2)
                        referencia = cantos_ref.mean(axis=0)

            entrada = (sentido * frequencia, 0) if eixo == 0 else (0, sentido * frequencia)
            _, _, bloqueios = aplicar_limites(*entrada, limites)
            if fase is not None:
                x, y = centro if centro is not None else ("", "")
                diagnostico = (
                    *(referencia if referencia is not None else ("", "")),
                    *(cantos_eixo.ravel() if cantos_eixo is not None else ("",) * 8),
                    *(cantos_ref.ravel() if cantos_ref is not None else ("",) * 8),
                )
                amostras.append((tempo_quadro - inicio, x, y, centro is not None,
                                 *comando, fase, diagnostico))
                if centro is not None:
                    trajeto.append(tuple(np.rint(centro).astype(int)))
                try:
                    agora = time.monotonic()
                    if tipo == "pulso" and centro is None:
                        finalizar("marcador_perdido")
                    elif fase in ("antes", "pulso") and any(bloqueios):
                        finalizar("limite")
                    elif fase == "antes" and agora >= prazo:
                        enviar(entrada)
                        fase = "pulso"
                        prazo = ultimo_envio + duracao
                    elif fase == "pulso" and agora >= prazo:
                        enviar((0, 0))
                        fase = "depois"
                        prazo = ultimo_envio + 5.0
                    elif fase in ("ruido", "depois") and agora >= prazo:
                        finalizar("concluido")
                    elif fase == "pulso" and agora - ultimo_envio >= intervalo_envio:
                        enviar(entrada)
                except (OSError, ValueError):
                    serial_ok = False
                    finalizar("falha_serial")

            tela = desenhar(painel, frame, margens, grade, centro, trajeto, amostras,
                            eixo, sentido, frequencia, duracao, fase, mensagem, serial_ok)
            cv2.imshow(janela, tela)
            tecla = cv2.waitKeyEx(1)
            if not janela_aberta(janela) or tecla in (ord("q"), ord("Q")):
                saida = True
                break
            if atalho_janela(janela, tecla):
                continue
            if tecla == 27 or (tecla == ord(" ") and fase is not None):
                if fase is None:
                    break
                finalizar("cancelado")
            elif tecla in (ord("g"), ord("G")):
                grade = not grade
            elif fase is None:
                if tecla in (ord("b"), ord("B")):
                    if executar_analise(janela, painel):
                        saida = True
                        break
                    continue
                if tecla in (ord("i"), ord("I")):
                    break
                if tecla in (ord("x"), ord("X"), ord("y"), ord("Y")):
                    eixo = int(tecla in (ord("y"), ord("Y")))
                elif tecla in (ord("d"), ord("D")):
                    sentido *= -1
                elif tecla in (ord("+"), ord("=")):
                    frequencia = min(600, frequencia + 50)
                elif tecla in (ord("-"), ord("_")):
                    frequencia = max(50, frequencia - 50)
                elif tecla in (0x280000, 0x01000015, ord("a"), ord("A"), ord("[")):
                    duracao = max(0.2, round(duracao - 0.1, 1))
                elif tecla in (0x260000, 0x01000013, ord("e"), ord("E"), ord("]"), ord("}")):
                    duracao = min(50.0, round(duracao + 0.1, 1))
                elif tecla in (10, 13, ord("r"), ord("R")):
                    ruido = tecla in (ord("r"), ord("R"))
                    if not ruido and not serial_ok:
                        mensagem = "Pulso requer serial ativa"
                    elif not ruido and centro is None:
                        mensagem = "Pulso requer marcador do eixo visivel"
                    elif not ruido and any(bloqueios):
                        mensagem = "Margem bloqueia o sentido escolhido"
                    else:
                        amostras.clear()
                        comandos.clear()
                        trajeto.clear()
                        tipo = "ruido" if ruido else "pulso"
                        fase = "ruido" if ruido else "antes"
                        inicio = time.monotonic()
                        prazo = inicio + (5.0 if ruido else 3.0)
                        gravacao = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                        mensagem = ""
                        if not parar():
                            serial_ok = False
                            finalizar("falha_serial")
    finally:
        if fase is not None:
            finalizar("interrompido")
        else:
            parar()
        painel.take_clicks()
    return saida


def desenhar(painel, frame, margens, grade, centro, trajeto, amostras,
             eixo, sentido, frequencia, duracao, fase, mensagem, serial_ok):
    w, h = painel.width, painel.height
    tela = np.full((h, w, 3), BG, dtype=np.uint8)
    label(tela, "IDENTIFICACAO EM MALHA ABERTA", 18, 34, 0.72, TEXT, 2)
    label(tela, "Serial ativa" if serial_ok else "Serial offline", w - 155, 34, 0.52,
          GREEN if serial_ok else ORANGE)

    lateral = max(300, w // 3)
    area_w, area_h = w - lateral - 54, h - 166
    fh, fw = frame.shape[:2]
    escala = min(area_w / fw, area_h / fh)
    vw, vh = int(fw * escala), int(fh * escala)
    ox, oy = 18 + (area_w - vw) // 2, 53 + (area_h - vh) // 2
    tela[oy:oy + vh, ox:ox + vw] = cv2.resize(frame, (vw, vh))

    def ponto(x, y):
        return ox + round(x * escala), oy + round(y * escala)

    x1, x2, y1, y2 = margens
    if grade:
        for x in range(x1, x2, 40):
            cv2.line(tela, ponto(x, y1), ponto(x, y2), (120, 120, 120), 1)
        for y in range(y1, y2, 40):
            cv2.line(tela, ponto(x1, y), ponto(x2, y), (120, 120, 120), 1)
    cv2.rectangle(tela, ponto(x1, y1), ponto(x2, y2), CYAN, 1)
    if len(trajeto) > 1:
        cv2.polylines(tela, [np.array([ponto(*p) for p in trajeto], dtype=np.int32)],
                      False, ORANGE, 2, cv2.LINE_AA)
    if centro is not None:
        cv2.circle(tela, ponto(*centro), 4, GREEN, -1, cv2.LINE_AA)

    sx = w - lateral - 18
    box(tela, (sx, 53, lateral, 99), CARD)
    sinal = "+" if sentido > 0 else "-"
    label(tela, f"{'XY'[eixo]}  {sinal}{frequencia} Hz  |  {duracao:.1f} s", sx + 14, 81, 0.60, TEXT, 2)
    etapa = {None: "Pronto", "antes": "Antes do pulso", "pulso": "Pulso ativo",
             "depois": "Depois do pulso", "ruido": "Medindo ruido"}[fase]
    label(tela, etapa, sx + 14, 106, 0.5, CYAN)
    leitura = "Aguardando ArUco" if centro is None else f"X {centro[0]:.1f} px | Y {centro[1]:.1f} px"
    label(tela, leitura, sx + 14, 132, 0.47, MUTED)

    validas = [row for row in amostras[-200:] if row[3]]
    origem = next(((row[1], row[2]) for row in amostras if row[3]), (0, 0))
    dx = [row[1] - origem[0] for row in validas]
    dy = [row[2] - origem[1] for row in validas]
    fx = [row[4] for row in amostras[-200:]]
    fy = [row[5] for row in amostras[-200:]]
    altura = max(75, (area_h - 121) // 2)
    painel._plot(tela, (sx, 162, lateral, altura), "Deslocamento", dx, dy,
                 (ORANGE, PURPLE), max(5, round(max(map(abs, dx + dy), default=0) + 1)), "px")
    painel._plot(tela, (sx, 172 + altura, lateral, altura), "Comando", fx, fy,
                 (CYAN, GREEN), 500, "Hz")

    label(tela, mensagem, 18, h - 79, 0.48, CYAN)
    label(tela, "X/Y eixo  |  D sentido  |  +/- frequencia  |  Setas cima/baixo: duracao", 18, h - 52, 0.5, TEXT)
    label(tela, "ENTER pulso  |  R ruido  |  G grade  |  B analise  |  ESC cancelar/sair", 18, h - 25, 0.5, TEXT)
    label(tela, "M minimizar  |  F11 tela cheia  |  Q fechar",
          w - 325, h - 25, 0.44, MUTED)
    return tela


if __name__ == "__main__":
    from teste_aruco import main

    main()
