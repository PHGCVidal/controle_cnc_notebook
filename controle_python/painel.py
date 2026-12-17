"""Painel único em OpenCV; não contém lógica de controle dos motores."""

import ctypes
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np


ARQUIVO_GANHOS = Path(__file__).resolve().with_name("ganhos_pid.json")

BG = (20, 23, 28)
CARD = (31, 35, 42)
BORDER = (55, 61, 69)
TEXT = (235, 238, 242)
MUTED = (151, 160, 171)
CYAN = (216, 190, 78)
ORANGE = (78, 163, 242)
PURPLE = (218, 123, 183)
GREEN = (133, 202, 96)
RED = (91, 99, 235)


def screen_size():
    """Obtém o tamanho físico do monitor no Windows, com fallback portátil."""
    try:
        ctypes.windll.user32.SetProcessDPIAware()
        return (ctypes.windll.user32.GetSystemMetrics(0),
                ctypes.windll.user32.GetSystemMetrics(1))
    except (AttributeError, OSError):
        return 1280, 720


def janela_aberta(janela):
    try:
        return cv2.getWindowProperty(janela, cv2.WND_PROP_VISIBLE) > 0
    except cv2.error:
        return False


def atalho_janela(janela, tecla):
    if tecla in (0x7A0000, 0x0100003A):  # F11, Win32 e Qt
        atual = cv2.getWindowProperty(janela, cv2.WND_PROP_FULLSCREEN)
        novo = cv2.WINDOW_NORMAL if atual == cv2.WINDOW_FULLSCREEN else cv2.WINDOW_FULLSCREEN
        cv2.setWindowProperty(janela, cv2.WND_PROP_FULLSCREEN, novo)
        return True
    if tecla in (ord("m"), ord("M")):
        try:
            user32 = ctypes.windll.user32
            localizar = user32.FindWindowW
            localizar.argtypes = (ctypes.c_wchar_p, ctypes.c_wchar_p)
            localizar.restype = ctypes.c_void_p
            hwnd = localizar(None, janela)
            if hwnd:
                mostrar = user32.ShowWindow
                mostrar.argtypes = (ctypes.c_void_p, ctypes.c_int)
                mostrar(hwnd, 6)  # SW_MINIMIZE
        except AttributeError:
            pass
        return True
    return False


def label(img, value, x, y, scale=0.55, color=TEXT, thickness=1):
    cv2.putText(img, str(value), (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)


def box(img, rect, color=CARD, radius=12):
    x, y, w, h = map(int, rect)
    r = min(radius, w // 2, h // 2)
    cv2.rectangle(img, (x + r, y), (x + w - r, y + h), color, -1)
    cv2.rectangle(img, (x, y + r), (x + w, y + h - r), color, -1)
    for cx in (x + r, x + w - r):
        for cy in (y + r, y + h - r):
            cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)


class Painel:
    def __init__(self, width, height):
        self.width, self.height = width, height
        self.gains = {"Kp": 10, "Ki": 0, "Kd": 5}
        self.maximum = {"Kp": 2000, "Ki": 2000, "Kd": 2000}
        self.carregar_ganhos()
        self.slider_rects = {}
        self.campos_ganho = {}
        self.edicao_ganho = None
        self.texto_ganho = ""
        self.substituir_texto = False
        self.erro_ganho = False
        self.permite_edicao = False
        self.link_pasta_csv = None
        self.button_rects = {}
        self.dragging = None
        self.arm_click = False
        self.tare_click = False

    def mouse(self, event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            for nome, (rx, ry, rw, rh) in self.campos_ganho.items():
                if rx <= x <= rx + rw and ry <= y <= ry + rh:
                    if not self.permite_edicao:
                        return
                    if self.edicao_ganho != nome and not self.confirmar_edicao():
                        return
                    self.edicao_ganho = nome
                    self.texto_ganho = f"{self.gains[nome] / 100:.4f}"
                    self.substituir_texto = True
                    self.erro_ganho = False
                    return
            if not self.confirmar_edicao():
                return
            if self.link_pasta_csv is not None:
                pasta, (rx, ry, rw, rh) = self.link_pasta_csv
                if rx <= x <= rx + rw and ry <= y <= ry + rh:
                    try:
                        os.startfile(pasta)
                    except OSError as erro:
                        print(f"Falha ao abrir a pasta dos ensaios: {erro}")
                    return
            for name, rect in self.slider_rects.items():
                rx, ry, rw, rh = rect
                if rx <= x <= rx + rw and ry - 14 <= y <= ry + rh + 14:
                    self.dragging = name
                    self._set_slider(name, x)
                    return
            for name, rect in self.button_rects.items():
                rx, ry, rw, rh = rect
                if rx <= x <= rx + rw and ry <= y <= ry + rh:
                    if name == "arm":
                        self.arm_click = True
                    elif name == "tare":
                        self.tare_click = True
                    return
        elif event == cv2.EVENT_MOUSEMOVE and self.dragging is not None:
            self._set_slider(self.dragging, x)
        elif event == cv2.EVENT_LBUTTONUP and self.dragging is not None:
            self.dragging = None
            self.salvar_ganhos()

    def _set_slider(self, name, x):
        left, _, width, _ = self.slider_rects[name]
        fraction = max(0.0, min(1.0, (x - left) / width))
        self.gains[name] = round(fraction * self.maximum[name])

    def valor_edicao(self):
        try:
            valor = float(self.texto_ganho.replace(",", "."))
        except ValueError:
            return None
        if 0 <= valor <= self.maximum[self.edicao_ganho] / 100:
            return round(valor, 4) * 100
        return None

    def confirmar_edicao(self):
        if self.edicao_ganho is None:
            return True
        valor = self.valor_edicao()
        if valor is None:
            self.erro_ganho = True
            return False
        self.gains[self.edicao_ganho] = valor
        self.edicao_ganho = None
        self.salvar_ganhos()
        return True

    def tecla_edicao_ganho(self, tecla):
        if self.edicao_ganho is None:
            return False
        if tecla in (10, 13):
            self.confirmar_edicao()
        elif tecla == 27:
            self.edicao_ganho = None
        elif tecla == 1:  # Ctrl+A
            self.substituir_texto = True
        elif tecla == 8:
            self.texto_ganho = "" if self.substituir_texto else self.texto_ganho[:-1]
            self.substituir_texto = self.erro_ganho = False
        elif tecla in map(ord, "0123456789.,"):
            texto = "" if self.substituir_texto else self.texto_ganho
            if len(texto) < 6 and (chr(tecla).isdigit() or not any(c in texto for c in ".,")):
                self.texto_ganho = texto + chr(tecla)
                self.substituir_texto = self.erro_ganho = False
        return True

    def definir_ganhos(self, texto):
        try:
            kp, ki, kd = (float(valor.replace(",", ".")) for valor in texto.split())
        except ValueError:
            raise ValueError("Informe tres numeros separados por espacos.") from None
        ganhos = {"Kp": kp, "Ki": ki, "Kd": kd}
        if any(not 0 <= valor <= self.maximum[nome] / 100 for nome, valor in ganhos.items()):
            raise ValueError("Use Kp entre 0 e 20 e Ki/Kd entre 0 e 2.")
        self.gains.update({nome: round(valor, 4) * 100 for nome, valor in ganhos.items()})

    def carregar_ganhos(self):
        try:
            dados = json.loads(ARQUIVO_GANHOS.read_text(encoding="utf-8"))
            self.definir_ganhos(" ".join(str(dados[nome]) for nome in ("Kp", "Ki", "Kd")))
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, KeyError) as erro:
            print(f"Falha ao carregar os ganhos do PID: {erro}")

    def salvar_ganhos(self):
        temporario = None
        try:
            dados = {nome: round(valor / 100, 4) for nome, valor in self.gains.items()}
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=ARQUIVO_GANHOS.parent,
                                    prefix=".ganhos_pid-", suffix=".tmp", delete=False) as arquivo:
                temporario = Path(arquivo.name)
                json.dump(dados, arquivo, indent=2)
                arquivo.write("\n")
            temporario.replace(ARQUIVO_GANHOS)
        except OSError as erro:
            print(f"Falha ao salvar os ganhos do PID: {erro}")
        finally:
            if temporario is not None:
                try:
                    temporario.unlink(missing_ok=True)
                except OSError:
                    pass

    def take_clicks(self):
        arm, tare = self.arm_click, self.tare_click
        self.arm_click = self.tare_click = False
        return arm, tare

    def _plot(self, canvas, rect, title, first, second, colors, max_value, unit):
        x, y, w, h = rect
        box(canvas, rect)
        label(canvas, title, x + 18, y + 26, 0.55, TEXT, 2)
        label(canvas, f"{unit}  +/-{max_value:g}", x + w - 125, y + 25, 0.4, MUTED)
        left, right = x + 18, x + w - 18
        top, bottom = y + 44, y + h - 32
        mid = (top + bottom) // 2
        for frac in (0.25, 0.5, 0.75):
            yy = int(top + (bottom - top) * frac)
            cv2.line(canvas, (left, yy), (right, yy), BORDER if frac == 0.5 else (42, 47, 54), 1, cv2.LINE_AA)
        for series, color in ((first, colors[0]), (second, colors[1])):
            if len(series) < 2:
                continue
            values = np.asarray(series[-200:], dtype=np.float32)
            xs = np.linspace(left, right, len(values)).astype(np.int32)
            ys = np.clip(mid - values * ((bottom - top) / (2 * max_value)), top, bottom).astype(np.int32)
            points = np.stack((xs, ys), axis=1)
            cv2.polylines(canvas, [points], False, color, 2, cv2.LINE_AA)
        label(canvas, "X", left, y + h - 9, 0.4, colors[0], 2)
        label(canvas, "Y", left + 34, y + h - 9, 0.4, colors[1], 2)

    def render(self, frame, state, histories):
        w, h = self.width, self.height
        canvas = np.full((h, w, 3), BG, dtype=np.uint8)
        margin = max(16, int(w * 0.012))
        gap = margin
        top = 72
        footer = 75
        side_w = max(340, int(w * 0.29))
        camera_w = w - side_w - 3 * margin
        camera_h = h - top - footer - margin
        side_x = margin + camera_w + gap
        side_h = camera_h

        label(canvas, "CONTROLE CNC", margin, 43, 0.8, TEXT, 2)
        serial_color = GREEN if state["serial"] else RED
        cv2.circle(canvas, (w - margin - 132, 35), 6, serial_color, -1, cv2.LINE_AA)
        label(canvas, "Serial" if state["serial"] else "Serial offline",
              w - margin - 116, 41, 0.52, MUTED)

        camera_rect = (margin, top, camera_w, camera_h)
        box(canvas, camera_rect, CARD)
        fh, fw = frame.shape[:2]
        scale = min(camera_w / fw, camera_h / fh)
        show_w, show_h = int(fw * scale), int(fh * scale)
        show_x = margin + (camera_w - show_w) // 2
        show_y = top + (camera_h - show_h) // 2
        canvas[show_y:show_y + show_h, show_x:show_x + show_w] = cv2.resize(
            frame, (show_w, show_h), interpolation=cv2.INTER_LINEAR)

        # Os limites vêm das coordenadas originais da câmera e acompanham o redimensionamento.
        limits = state["limits"]
        x1, x2, y1, y2 = limits
        p1 = (show_x + round(x1 * scale), show_y + round(y1 * scale))
        p2 = (show_x + round(x2 * scale), show_y + round(y2 * scale))
        cv2.rectangle(canvas, p1, p2, (120, 150, 160), 1, cv2.LINE_AA)
        esquerda, direita, topo, base = state["limit_hits"]
        if esquerda:
            cv2.line(canvas, p1, (p1[0], p2[1]), RED, 3, cv2.LINE_AA)
        if direita:
            cv2.line(canvas, (p2[0], p1[1]), p2, RED, 3, cv2.LINE_AA)
        if topo:
            cv2.line(canvas, p1, (p2[0], p1[1]), RED, 3, cv2.LINE_AA)
        if base:
            cv2.line(canvas, (p1[0], p2[1]), p2, RED, 3, cv2.LINE_AA)
        if esquerda or direita or topo or base:
            axes = "X/Y" if (esquerda or direita) and (topo or base) else "X" if esquerda or direita else "Y"
            label(canvas, f"BORDA {axes}", w - margin - 290, 41, 0.53, RED, 2)

        plot_h = max(135, int(side_h * 0.265))
        self._plot(canvas, (side_x, top, side_w, plot_h), "Erro de posicao",
                   histories[0], histories[1], (ORANGE, PURPLE), 50, "mm")
        self._plot(canvas, (side_x, top + plot_h + 10, side_w, plot_h), "Velocidade dos motores",
                   histories[2], histories[3], (CYAN, GREEN), 2500, "Hz")

        controls_y = top + 2 * (plot_h + 10)
        controls_h = top + side_h - controls_y
        box(canvas, (side_x, controls_y, side_w, controls_h))
        label(canvas, "Ajuste PID", side_x + 18, controls_y + 28, 0.58, TEXT, 2)
        inner_x, inner_w = side_x + 20, side_w - 40
        first_y = controls_y + 59
        row_gap = max(39, min(54, (controls_h - 135) // 3))
        self.slider_rects.clear()
        self.campos_ganho.clear()
        self.permite_edicao = not (state["armed"] or state["home"])
        if not self.permite_edicao:
            self.edicao_ganho = None
        for index, name in enumerate(("Kp", "Ki", "Kd")):
            yy = first_y + index * row_gap
            label(canvas, name, inner_x, yy, 0.53, MUTED)
            campo = (inner_x + inner_w - 88, yy - 18, 88, 24)
            self.campos_ganho[name] = campo
            editando = self.edicao_ganho == name
            cor = RED if editando and self.erro_ganho else CYAN if editando else BORDER
            box(canvas, campo, cor, 5)
            texto = self.texto_ganho if editando else f"{self.gains[name] / 100:.4f}"
            label(canvas, texto + ("|" if editando and not self.substituir_texto else ""),
                  campo[0] + 8, yy, 0.55, BG if editando else TEXT, 2)
            valor = self.valor_edicao() if editando else None
            if valor is None:
                valor = self.gains[name]
            track_y = yy + 12
            cv2.line(canvas, (inner_x, track_y), (inner_x + inner_w, track_y), BORDER, 5, cv2.LINE_AA)
            knob_x = inner_x + round(inner_w * valor / self.maximum[name])
            cv2.line(canvas, (inner_x, track_y), (knob_x, track_y), CYAN, 5, cv2.LINE_AA)
            cv2.circle(canvas, (knob_x, track_y), 8, TEXT, -1, cv2.LINE_AA)
            self.slider_rects[name] = (inner_x, track_y - 5, inner_w, 10)

        button_y = controls_y + controls_h - 57
        button_w = (inner_w - 10) // 2
        self.button_rects = {
            "arm": (inner_x, button_y, button_w, 40),
            "tare": (inner_x + button_w + 10, button_y, button_w, 40),
        }
        box(canvas, self.button_rects["arm"], RED if state["armed"] else (58, 91, 71), 8)
        box(canvas, self.button_rects["tare"], (59, 65, 73), 8)
        label(canvas, "Desarmar" if state["armed"] else "Armar", inner_x + 15,
              button_y + 27, 0.54, TEXT, 2)
        label(canvas, "Zerar tara", inner_x + button_w + 25, button_y + 27,
              0.54, TEXT, 2)

        footer_y = h - footer + 12
        state_color = RED if state["armed"] else GREEN
        cv2.circle(canvas, (margin + 8, footer_y + 16), 7, state_color, -1, cv2.LINE_AA)
        motor_status = "INDO PARA HOME" if state["home"] else (
            "MOTORES ARMADOS" if state["armed"] else "MOTORES TRAVADOS")
        label(canvas, motor_status,
              margin + 24, footer_y + 22, 0.58, TEXT, 2)
        if state["measured"]:
            label(canvas, f"X  {state['dx']:+.1f} mm", margin + 270, footer_y + 22, 0.62, ORANGE, 2)
            label(canvas, f"Y  {state['dy']:+.1f} mm", margin + 460, footer_y + 22, 0.62, PURPLE, 2)
            label(canvas, f"Distancia  {state['dist']:.1f} mm", margin + 650,
                  footer_y + 22, 0.62, TEXT, 2)
        else:
            label(canvas, "Aguardando marcadores", margin + 270, footer_y + 22, 0.58, MUTED)
        self.link_pasta_csv = None
        mensagem = state.get("teste_ganhos")
        if mensagem:
            label(canvas, mensagem, margin, h - 24, 0.47, CYAN)
            pasta = state.get("pasta_csv_ganhos")
            if pasta is not None:
                largura, _ = cv2.getTextSize(mensagem, cv2.FONT_HERSHEY_SIMPLEX, 0.47, 1)[0]
                link_x = margin + largura + 15
                self.link_pasta_csv = (pasta, (link_x - 4, h - 40, 96, 22))
                label(canvas, "Abrir pasta", link_x, h - 24, 0.47, TEXT, 1)
                cv2.line(canvas, (link_x, h - 21), (link_x + 80, h - 21), CYAN, 1)
        label(canvas, f"O parada na tolerancia: {'LIGADA' if state['parada_na_tolerancia'] else 'DESLIGADA'}",
              margin, h - 47, 0.47, GREEN if state['parada_na_tolerancia'] else ORANGE, 1)
        label(canvas, "ESPACO armar  |  H home  |  C tara  |  I identificacao  |  B analise  |  T teste de ganhos", margin, h - 10, 0.44, MUTED)
        label(canvas, "M minimizar  |  F11 tela cheia  |  Q fechar",
              w - margin - 310, h - 10, 0.44, MUTED)
        return canvas
