import cv2
import numpy as np
import math
import serial
import time
from painel import Painel, atalho_janela, janela_aberta, screen_size
from identificacao import executar_identificacao
from analise_ensaio import executar_analise
from ensaio_ganhos import EnsaioGanhos


ID_EIXO = 1
ID_POSICAO = 0
CAMERA_INDEX = 0

CAMERA_MATRIX = np.array([
    [879.76488,   0.00000, 313.06010],
    [  0.00000, 880.96040, 252.01975],
    [  0.00000,   0.00000,   1.00000]
], dtype=np.float32)

DIST_COEFFS = np.array([
    [0.05604, -0.03711, 0.00483, -0.00307, -0.84138]
], dtype=np.float32)


OFFSET_EIXO_3D = np.array([0.0, 28.0, 0.0], dtype=np.float32)  
OFFSET_POS_3D  = np.array([0.0, 28.0, 0.0], dtype=np.float32)  



PORTA = 'COM3'
BAUDRATE = 115200
TAXA_ENVIO_SEGUNDOS = 0.2
FREQUENCIA_HOME_HZ = 1400.0
FREQUENCIA_AJUSTE_HOME_HZ = 100.0
QUADROS_CONFIRMACAO_HOME = 4
TAMANHO_ALVO_MM = 32.0
CRITERIO_ERRO = 0.05  
TOLERANCIA_MM = TAMANHO_ALVO_MM * CRITERIO_ERRO
RAIO_AMARELO_MM = 30.0
X_MIN_PX = 200
X_MAX_PX = 560
Y_MIN_PX = 85
Y_MAX_PX = 450


def detectar_limites_marcador(marker_corners):
    """Retorna contato com esquerda, direita, topo e base da área útil."""
    pontos = np.asarray(marker_corners, dtype=np.float32).reshape(-1, 2)
    return (
        bool(np.min(pontos[:, 0]) <= X_MIN_PX),
        bool(np.max(pontos[:, 0]) >= X_MAX_PX),
        bool(np.min(pontos[:, 1]) <= Y_MIN_PX),
        bool(np.max(pontos[:, 1]) >= Y_MAX_PX),
    )


def aplicar_limites(frequencia_x, frequencia_y, limites):
    esquerda, direita, topo, base = limites
    # O PID usa erro = setpoint - eixo: comando positivo desloca o eixo
    # para a direita (X) ou para baixo (Y) na imagem da câmera.
    bloqueio_x = (esquerda and frequencia_x < 0) or (direita and frequencia_x > 0)
    bloqueio_y = (topo and frequencia_y < 0) or (base and frequencia_y > 0)
    if bloqueio_x:
        frequencia_x = 0.0
    if bloqueio_y:
        frequencia_y = 0.0
    return frequencia_x, frequencia_y, (bloqueio_x, bloqueio_y)


def deve_enviar_comando(medicao_valida, bloqueios, anteriores, agora, ultimo_envio):
    novo_bloqueio = any(atual and not anterior for atual, anterior in
                        zip(bloqueios, anteriores))
    return novo_bloqueio or (medicao_valida and
                             (bloqueios != anteriores or agora - ultimo_envio >= TAXA_ENVIO_SEGUNDOS))


def calcular_erro_mm(ponto_pos_px, ponto_eixo_px, profundidade_eixo_mm,
                     tara_x_mm, tara_y_mm):
    """Erro visual no plano do eixo, em mm, usando a calibração da câmera."""
    pontos = np.asarray([ponto_pos_px, ponto_eixo_px], dtype=np.float32).reshape(2, 1, 2)
    normalizados = cv2.undistortPoints(pontos, CAMERA_MATRIX, DIST_COEFFS).reshape(2, 2)
    diferenca_mm = (normalizados[0] - normalizados[1]) * profundidade_eixo_mm
    return (
        float(diferenca_mm[0] - tara_x_mm),
        float(diferenca_mm[1] - tara_y_mm),
    )


def desenhar_circulo_tracejado(frame, centro, raio_px, cor):
    """Mostra o limite de tolerância sem cobrir o ponto do setpoint."""
    for inicio in range(0, 360, 90):
        cv2.ellipse(frame, centro, (raio_px, raio_px), 0,
                    inicio, inicio + 35, cor, 1, cv2.LINE_AA)


def create_aruco_detector():
    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    params = aruco.DetectorParameters()
    params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    if hasattr(aruco, "ArucoDetector"):
        detector = aruco.ArucoDetector(dictionary, params)
        def detect(gray): return detector.detectMarkers(gray)
        return aruco, dictionary, params, detect
    else:
        def detect(gray): return aruco.detectMarkers(gray, dictionary, parameters=params)
        return aruco, dictionary, params, detect

def main():
    aruco, dictionary, params, detect_markers = create_aruco_detector()
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened(): raise RuntimeError("Não foi possível abrir a câmara.")

    janela = "Controle CNC"
    largura, altura = screen_size()
    painel = Painel(largura, altura)
    cv2.namedWindow(janela, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(janela, round(largura * 0.85), round(altura * 0.8))
    cv2.setMouseCallback(janela, painel.mouse)

    esp = serial.Serial()
    esp.port = PORTA; esp.baudrate = BAUDRATE; esp.timeout = 0.05
    esp.setDTR(True); esp.setRTS(True)
    serial_conectada = False
    try:
        esp.open(); time.sleep(2); esp.reset_input_buffer()
        print("Conectado ao ESP32!"); serial_conectada = True
    except Exception as e:
        print(f"Aviso: Sem comunicação serial ({e}).")

    ultimo_tempo_envio = time.time()
    movimento_liberado = False
    parada_na_tolerancia = True
    ir_para_home = False
    home_cancelado = False
    ultimo_comando_home = None
    quadros_direita = quadros_base = 0
    tocou_direita = tocou_base = False
    
    memoria_pos_3d = None
    ultimo_tempo_visto = 0
    tara_x_mm = 0.0
    tara_y_mm = 0.0


    erro_anterior_x = 0.0
    erro_anterior_y = 0.0
    integral_x = 0.0
    integral_y = 0.0
    ultimo_tempo_pid = time.time()
    MM_PARA_PASSOS = 40.0 

    frequencia_x = 0.0
    frequencia_y = 0.0
    dx_mm = 0.0
    dy_mm = 0.0
    dist_mm = 0.0
    limites_ativos = (False, False, False, False)
    bloqueios_anteriores = (False, False)

    historico_erro_x = list()  
    historico_erro_y = list()
    historico_vel_x = list()
    historico_vel_y = list()
    MAX_PONTOS = 200 

    filtro_dx = 0.0
    filtro_dy = 0.0
    ALFA_FILTRO = 0.3 
    primeira_leitura_filtro = True

    ensaio = EnsaioGanhos()
    cancelou_ensaio = False
    falhou_serial = False
    while True:
        ok, frame = cap.read()
        instante_quadro = time.monotonic()
        if not ok: break

        kp = painel.gains["Kp"] / 100.0
        ki = painel.gains["Ki"] / 100.0
        kd = painel.gains["Kd"] / 100.0
        if ensaio.ativo:
            kp, ki, kd = ensaio.ganhos

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, rejected = detect_markers(gray)

        target_eixo_2d = None
        target_pos_2d = None
        ponto_eixo_px = None
        ponto_pos_px = None
        pos_3d_eixo = None
        pos_3d_posicao = None
        posicao_detectada_neste_frame = False
        eixo_detectado_neste_frame = False

        if ids is not None and len(ids) > 0:
            aruco.drawDetectedMarkers(frame, corners, ids)
            ids_flat = ids.flatten()

            for marker_corners, marker_id in zip(corners, ids_flat):
                
                if marker_id == ID_EIXO:
                    tamanho_atual_mm = 42.0  
                    # O marcador do eixo é a peça móvel; o ID_POSICAO é o setpoint.
                    limites_ativos = detectar_limites_marcador(marker_corners)
                    eixo_detectado_neste_frame = True
                elif marker_id == ID_POSICAO:
                    tamanho_atual_mm = 32.0 
                else:
                    continue 
                
                obj_points = np.array([
                    [-tamanho_atual_mm/2,  tamanho_atual_mm/2, 0],
                    [ tamanho_atual_mm/2,  tamanho_atual_mm/2, 0],
                    [ tamanho_atual_mm/2, -tamanho_atual_mm/2, 0],
                    [-tamanho_atual_mm/2, -tamanho_atual_mm/2, 0]
                ], dtype=np.float32)
                
                sucesso, rvec, tvec = cv2.solvePnP(
                    obj_points, marker_corners, CAMERA_MATRIX, DIST_COEFFS, flags=cv2.SOLVEPNP_IPPE_SQUARE
                )

                if sucesso:
                    R, _ = cv2.Rodrigues(rvec)

                    if marker_id == ID_EIXO:
                        target_3d = np.dot(R, OFFSET_EIXO_3D) + tvec.flatten()
                        pos_3d_eixo = target_3d
                        p_2d, _ = cv2.projectPoints(target_3d.reshape(1,3), np.zeros(3), np.zeros(3), CAMERA_MATRIX, DIST_COEFFS)
                        ponto_eixo_px = p_2d.reshape(2)
                        target_eixo_2d = tuple(np.rint(ponto_eixo_px).astype(int))
                        cv2.circle(frame, target_eixo_2d, 3, (0, 255, 0), -1)

                    elif marker_id == ID_POSICAO:
                        target_3d = np.dot(R, OFFSET_POS_3D) + tvec.flatten()
                        pos_3d_posicao = target_3d
                        posicao_detectada_neste_frame = True
                        p_2d, _ = cv2.projectPoints(target_3d.reshape(1,3), np.zeros(3), np.zeros(3), CAMERA_MATRIX, DIST_COEFFS)
                        ponto_pos_px = p_2d.reshape(2)
                        target_pos_2d = tuple(np.rint(ponto_pos_px).astype(int))
                        cv2.circle(frame, target_pos_2d, 3, (255, 140, 0), -1)

        if pos_3d_posicao is not None:
            memoria_pos_3d = pos_3d_posicao.copy()
            ultimo_tempo_visto = time.time()
        else:
            tempo_cego = time.time() - ultimo_tempo_visto
            if memoria_pos_3d is not None and tempo_cego < 10000.0 and not ir_para_home:
                pos_3d_posicao = memoria_pos_3d
                p_2d, _ = cv2.projectPoints(pos_3d_posicao.reshape(1,3), np.zeros(3), np.zeros(3), CAMERA_MATRIX, DIST_COEFFS)
                ponto_pos_px = p_2d.reshape(2)
                target_pos_2d = tuple(np.rint(ponto_pos_px).astype(int))
                cv2.circle(frame, target_pos_2d, 3, (100, 100, 100), -1)

        medicao_valida = (ponto_eixo_px is not None and ponto_pos_px is not None
                          and pos_3d_eixo is not None)
        if ensaio.ativo:
            medicao_valida = ponto_eixo_px is not None and pos_3d_eixo[2] > 0
        if medicao_valida:
            
            # 1. Posição Bruta vista pela câmera
            if ensaio.ativo:
                deslocamento = tuple(-valor for valor in calcular_erro_mm(
                    ensaio.origem, ponto_eixo_px, pos_3d_eixo[2], 0.0, 0.0))
                dx_bruto, dy_bruto = (alvo - atual for alvo, atual in
                                      zip(ensaio.referencia, deslocamento))
                if ensaio.eixo == 0:
                    dy_bruto = 0.0
                else:
                    dx_bruto = 0.0
            else:
                dx_bruto, dy_bruto = calcular_erro_mm(
                    ponto_pos_px, ponto_eixo_px, pos_3d_eixo[2],
                    tara_x_mm, tara_y_mm)

            # 2. Aplicação do Filtro Exponencial (EMA)
            if primeira_leitura_filtro:
                filtro_dx = dx_bruto
                filtro_dy = dy_bruto
                primeira_leitura_filtro = False
            else:
                filtro_dx = (ALFA_FILTRO * dx_bruto) + ((1.0 - ALFA_FILTRO) * filtro_dx)
                filtro_dy = (ALFA_FILTRO * dy_bruto) + ((1.0 - ALFA_FILTRO) * filtro_dy)

            # 3. Repassa os valores limpos para o resto do sistema
            dx_mm = filtro_dx
            dy_mm = filtro_dy
            dist_mm = math.hypot(dx_mm, dy_mm)

            if target_eixo_2d is not None and target_pos_2d is not None:
                cv2.line(frame, target_eixo_2d, target_pos_2d, (255, 255, 0), 2)

            tempo_atual_pid = time.time()
            dt = tempo_atual_pid - ultimo_tempo_pid
            ultimo_tempo_pid = tempo_atual_pid
            if dt <= 0: dt = 0.001 

            tolerancia_mm = ensaio.tolerancia_mm if ensaio.ativo else TOLERANCIA_MM
            if ir_para_home:
                erro_anterior_x, erro_anterior_y = dx_mm, dy_mm
            elif (not movimento_liberado or
                  (dist_mm <= tolerancia_mm and (ensaio.ativo or parada_na_tolerancia))):
                integral_x = 0.0; integral_y = 0.0
                frequencia_x = 0.0; frequencia_y = 0.0
            else:
                erro_x = dx_mm
                erro_y = dy_mm

                integral_x += erro_x * dt
                integral_y += erro_y * dt
                LIMITE_INT = 300.0
                integral_x = max(min(integral_x, LIMITE_INT), -LIMITE_INT)
                integral_y = max(min(integral_y, LIMITE_INT), -LIMITE_INT)

                derivada_x = (erro_x - erro_anterior_x) / dt
                derivada_y = (erro_y - erro_anterior_y) / dt
                erro_anterior_x = erro_x; erro_anterior_y = erro_y

                saida_x_mm = (kp * erro_x) + (ki * integral_x) + (kd * derivada_x)
                saida_y_mm = (kp * erro_y) + (ki * integral_y) + (kd * derivada_y)

                frequencia_x = saida_x_mm * MM_PARA_PASSOS
                frequencia_y = saida_y_mm * MM_PARA_PASSOS

                LIMITADOR_FREQ = 2000.0 if ensaio.ativo else 2500.0 
                frequencia_x = max(min(frequencia_x, LIMITADOR_FREQ), -LIMITADOR_FREQ)
                frequencia_y = max(min(frequencia_y, LIMITADOR_FREQ), -LIMITADOR_FREQ)

        if posicao_detectada_neste_frame and target_pos_2d is not None:
            profundidade_ref = (pos_3d_eixo[2] if pos_3d_eixo is not None
                                else pos_3d_posicao[2])
            if profundidade_ref > 0:
                raio_tolerancia_px = max(1, round(
                    TOLERANCIA_MM * CAMERA_MATRIX[0, 0] / profundidade_ref))
                desenhar_circulo_tracejado(
                    frame, target_pos_2d, raio_tolerancia_px, (255, 200, 0))

        executando_home = ir_para_home
        if executando_home:
            _, direita, _, base = limites_ativos
            interrompido = home_cancelado or not eixo_detectado_neste_frame
            if not interrompido:
                quadros_direita = quadros_direita + 1 if direita else 0
                quadros_base = quadros_base + 1 if base else 0
                tocou_direita = tocou_direita or direita
                tocou_base = tocou_base or base

            confirmado = min(quadros_direita, quadros_base) >= QUADROS_CONFIRMACAO_HOME
            if interrompido or confirmado:
                frequencia_x = frequencia_y = 0.0
                ir_para_home = False
                movimento_liberado = False
            else:
                velocidade_x = FREQUENCIA_AJUSTE_HOME_HZ if tocou_direita else FREQUENCIA_HOME_HZ
                velocidade_y = FREQUENCIA_AJUSTE_HOME_HZ if tocou_base else FREQUENCIA_HOME_HZ
                frequencia_x = 0.0 if direita else velocidade_x
                frequencia_y = 0.0 if base else velocidade_y

        frequencia_x, frequencia_y, bloqueios = aplicar_limites(
            frequencia_x, frequencia_y, limites_ativos)
        fim_ensaio = None
        if ensaio.ativo:
            ensaio.registrar("quadro", instante_quadro,
                             deslocamento if medicao_valida else ("", ""),
                             (dx_mm, dy_mm) if medicao_valida else ("", ""))
            if cancelou_ensaio:
                fim_ensaio = "cancelado"
            elif not medicao_valida:
                fim_ensaio = "marcador_perdido"
            elif any(bloqueios):
                fim_ensaio = "limite"
            elif instante_quadro - ensaio.inicio >= 40.0:
                fim_ensaio = "concluido"
            if fim_ensaio:
                frequencia_x = frequencia_y = 0.0
                movimento_liberado = False
        if bloqueios[0]:
            integral_x = 0.0
            erro_anterior_x = dx_mm
        if bloqueios[1]:
            integral_y = 0.0
            erro_anterior_y = dy_mm
        tempo_atual = time.time()
        novo_bloqueio = any(atual and not anterior for atual, anterior in
                            zip(bloqueios, bloqueios_anteriores))
        if novo_bloqueio and not medicao_valida:
            frequencia_x = frequencia_y = 0.0
        comando_home = (frequencia_x, frequencia_y)
        if executando_home:
            enviar = (not ir_para_home or comando_home != ultimo_comando_home
                      or tempo_atual - ultimo_tempo_envio >= TAXA_ENVIO_SEGUNDOS)
        else:
            enviar = deve_enviar_comando(
                medicao_valida, bloqueios, bloqueios_anteriores,
                tempo_atual, ultimo_tempo_envio)
        if ensaio.ativo and ensaio.comando != (0.0, 0.0) and frequencia_x == frequencia_y == 0:
            enviar = True
        if serial_conectada and (enviar or fim_ensaio):
            comando_formatado = f"{frequencia_x:.1f},{frequencia_y:.1f}\n"
            try:
                inicio_envio = time.monotonic()
                pacote = comando_formatado.encode('utf-8')
                if esp.write(pacote) != len(pacote):
                    raise OSError("Envio serial incompleto")
                if ensaio.ativo:
                    ensaio.comando = tuple(map(float, comando_formatado.strip().split(",")))
                    ensaio.registrar("serial", inicio_envio)
                esp.flush()
            except OSError:
                if ensaio.ativo:
                    falhou_serial = True
                    fim_ensaio = "falha_serial"
                    movimento_liberado = False
                    frequencia_x = frequencia_y = 0.0
            ultimo_tempo_envio = tempo_atual
            if executando_home:
                ultimo_comando_home = comando_home
        if fim_ensaio:
            ensaio.concluir(fim_ensaio)
            integral_x = integral_y = 0.0
            primeira_leitura_filtro = True
        bloqueios_anteriores = bloqueios

        historico_erro_x.append(dx_mm)
        historico_erro_y.append(dy_mm)
        historico_vel_x.append(frequencia_x)
        historico_vel_y.append(frequencia_y)
        
        if len(historico_erro_x) > MAX_PONTOS:
            historico_erro_x.pop(0); historico_erro_y.pop(0)
            historico_vel_x.pop(0); historico_vel_y.pop(0)

        tela = painel.render(frame, {
            "serial": serial_conectada,
            "armed": movimento_liberado,
            "home": ir_para_home,
            "parada_na_tolerancia": parada_na_tolerancia,
            "pasta_csv_ganhos": ensaio.pasta_csv,
            "teste_ganhos": (
                f"TESTE {'XY'[ensaio.eixo]} {ensaio.degrau:+.1f} mm | "
                f"Faixa +/-{ensaio.tolerancia_mm:.2f} mm | "
                f"{instante_quadro - ensaio.inicio:.1f}/20 s | ESC ou ESPACO cancela"
                if ensaio.ativo else
                f"TESTE {'XY'[ensaio.eixo]} {ensaio.degrau:+.1f} mm | +/-{ensaio.tolerancia_mm:.2f} mm | X/Y eixo | "
                "D sentido | setas distancia | ENTER inicia | ESC sai"
                if ensaio.configurando else ensaio.mensagem
            ),
            "measured": medicao_valida,
            "dx": dx_mm, "dy": dy_mm, "dist": dist_mm,
            "limits": (X_MIN_PX, X_MAX_PX, Y_MIN_PX, Y_MAX_PX),
            "limit_hits": limites_ativos,
        }, (historico_erro_x, historico_erro_y, historico_vel_x, historico_vel_y))
        cv2.imshow(janela, tela)
        key = cv2.waitKeyEx(1)
        clique_armar, clique_tara = painel.take_clicks()
        if not janela_aberta(janela) or key in (ord('q'), ord('Q')):
            break
        elif atalho_janela(janela, key):
            continue
        elif painel.tecla_edicao_ganho(key):
            continue
        elif ensaio.ativo:
            if key in (27, ord(' '), ord('t'), ord('T')) or clique_armar:
                cancelou_ensaio = True
        elif ensaio.configurando:
            if key in (27, ord('t'), ord('T')):
                ensaio.configurando = False
            elif key in (ord('x'), ord('X'), ord('y'), ord('Y')):
                ensaio.eixo = int(key in (ord('y'), ord('Y')))
            elif key in (ord('d'), ord('D')):
                ensaio.degrau *= -1
            elif key in (0x260000, 0x01000013, 0x280000, 0x01000015):
                subir = key in (0x260000, 0x01000013)
                magnitude = min(150.0, max(2.0, abs(ensaio.degrau) + (0.5 if subir else -0.5)))
                ensaio.degrau = math.copysign(magnitude, ensaio.degrau)
            elif key in (10, 13):
                _, _, impedido = aplicar_limites(*ensaio.referencia, limites_ativos)
                if (serial_conectada and not falhou_serial and ponto_eixo_px is not None
                        and pos_3d_eixo[2] > 0 and not any(impedido)):
                    agora = time.monotonic()
                    ensaio.iniciar(ponto_eixo_px, agora, (kp, ki, kd))
                    ensaio.registrar("referencia", agora, (0.0, 0.0), ensaio.referencia)
                    movimento_liberado = True
                    cancelou_ensaio = False
                    integral_x = integral_y = 0.0
                    erro_anterior_x, erro_anterior_y = ensaio.referencia
                    primeira_leitura_filtro = True
                    ultimo_tempo_envio = 0.0
                else:
                    print("Teste requer serial ativa, ArUco do eixo visivel e margem livre.")
        elif key in (ord('o'), ord('O')) and not ir_para_home:
            parada_na_tolerancia = not parada_na_tolerancia
        elif key in (ord('t'), ord('T')) and not ir_para_home and not movimento_liberado:
            ensaio.configurando = True
            ensaio.degrau = -abs(ensaio.degrau)
            ensaio.mensagem = ""
            ensaio.pasta_csv = None
        elif key in (ord('b'), ord('B')) and not ir_para_home and not movimento_liberado:
            if serial_conectada:
                try:
                    esp.write(b"0.0,0.0\n")
                    esp.flush()
                except OSError:
                    pass
            if executar_analise(janela, painel):
                break
            painel.take_clicks()
            ultimo_tempo_pid = time.time()
        elif key in (ord('i'), ord('I')) and not ir_para_home:
            movimento_liberado = False
            frequencia_x = frequencia_y = 0.0
            integral_x = integral_y = 0.0
            if executar_identificacao(
                    cap, esp if serial_conectada else None, painel, janela,
                    detect_markers, ID_EIXO, ID_POSICAO, (X_MIN_PX, X_MAX_PX, Y_MIN_PX, Y_MAX_PX),
                    detectar_limites_marcador, aplicar_limites, TAXA_ENVIO_SEGUNDOS):
                break
            primeiro_tempo_apos_ensaio = time.time()
            ultimo_tempo_pid = primeiro_tempo_apos_ensaio
            ultimo_tempo_envio = primeiro_tempo_apos_ensaio
            primeira_leitura_filtro = True
        elif key in (ord('h'), ord('H')) and not ir_para_home:
            if serial_conectada and eixo_detectado_neste_frame:
                ir_para_home = True
                home_cancelado = False
                ultimo_comando_home = None
                quadros_direita = quadros_base = 0
                tocou_direita = tocou_base = False
                integral_x = integral_y = 0.0
            else:
                print("Home requer serial ativa e marcador do eixo visivel.")
        elif key == ord(' ') or clique_armar:
            if ir_para_home:
                home_cancelado = True
            else:
                movimento_liberado = not movimento_liberado
        elif (key == ord('c') or clique_tara) and not ir_para_home:
            if pos_3d_eixo is not None and posicao_detectada_neste_frame:
                tara_x_mm, tara_y_mm = calcular_erro_mm(
                    ponto_pos_px, ponto_eixo_px, pos_3d_eixo[2], 0.0, 0.0)
                filtro_dx = filtro_dy = 0.0
                dx_mm = dy_mm = dist_mm = 0.0
                integral_x = integral_y = 0.0
                erro_anterior_x = erro_anterior_y = 0.0
                frequencia_x = frequencia_y = 0.0
                ultimo_tempo_envio = 0.0
                print(f"TARA REGISTRADA! Offset compensado: X={tara_x_mm:.2f}mm, Y={tara_y_mm:.2f}mm")
            else:
                print("Tara ignorada: os dois marcadores precisam estar visíveis.")

    if serial_conectada:
        try:
            esp.write(b"0.0,0.0\n")
            esp.flush()
            if ensaio.ativo:
                ensaio.comando = (0.0, 0.0)
                ensaio.registrar("serial", time.monotonic())
        except OSError:
            pass
        esp.close()
    if ensaio.ativo:
        ensaio.concluir("interrompido")
    cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
