import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ensaio_ganhos import PASTA_GANHOS
from painel import atalho_janela, janela_aberta


PASTA_ENSAIOS = Path(__file__).resolve().parent / "ensaios_identificacao"


@dataclass
class Ensaio:
    caminho: Path
    tempo: np.ndarray
    posicao: np.ndarray
    tempo_serial: np.ndarray
    frequencia: np.ndarray
    eixo: str
    resultado: str
    posicao_ref: np.ndarray | None = None

    @property
    def pulso(self):
        ativos = np.flatnonzero(np.any(self.frequencia != 0, axis=1))
        return self.tempo_serial[ativos[0]] if len(ativos) else None


@dataclass
class EnsaioMalhaFechada:
    caminho: Path
    quadros: np.ndarray
    comandos: np.ndarray
    referencia: tuple
    ganhos: tuple
    resultado: str


def ler_malha_fechada(caminho, leitor):
    colunas = {"evento", "t_s", "x_mm", "y_mm", "ref_x_mm", "ref_y_mm",
               "erro_x_mm", "erro_y_mm", "freq_x_hz", "freq_y_hz",
               "kp", "ki", "kd", "resultado"}
    if not colunas.issubset(leitor.fieldnames or []):
        raise ValueError("CSV de malha fechada incompleto.")
    quadros, comandos = [], []
    referencia, ganhos, resultado = (), (), ""
    for linha in leitor:
        t = float(linha["t_s"])
        if not np.isfinite(t):
            raise ValueError("CSV com tempo invalido.")
        if not referencia:
            referencia = (float(linha["ref_x_mm"]), float(linha["ref_y_mm"]))
            ganhos = tuple(float(linha[k]) for k in ("kp", "ki", "kd"))
            resultado = linha["resultado"]
        if linha["evento"] == "quadro":
            quadros.append((t, *(float(linha[k]) if linha[k] else np.nan
                                  for k in ("x_mm", "y_mm", "erro_x_mm", "erro_y_mm"))))
        elif linha["evento"] == "serial":
            comandos.append((t, float(linha["freq_x_hz"]), float(linha["freq_y_hz"])))
    if not referencia:
        raise ValueError("CSV de malha fechada sem registros.")
    return EnsaioMalhaFechada(
        caminho, np.asarray(sorted(quadros, key=lambda r: r[0])).reshape(-1, 5),
        np.asarray(sorted(comandos, key=lambda r: r[0])).reshape(-1, 3),
        referencia, ganhos, resultado,
    )


@dataclass
class Modelo:
    eixo: str
    ganho: float
    atraso: float
    rmse: float
    r2: float
    ruido: float
    razao_sinal_ruido: float
    avisos: tuple
    amostras_atenuadas: int


def ler_ensaio(caminho):
    caminho = Path(caminho)
    quadros, serial = [], []
    with caminho.open(encoding="utf-8-sig", newline="") as arquivo:
        leitor = csv.DictReader(arquivo)
        if "ref_x_mm" in (leitor.fieldnames or []):
            return ler_malha_fechada(caminho, leitor)
        colunas = {"evento", "t_s", "x_px", "y_px", "valido", "freq_x_hz",
                   "freq_y_hz", "eixo", "resultado"}
        if not colunas.issubset(leitor.fieldnames or []):
            raise ValueError("CSV fora do formato de identificacao.")
        tem_ref = {"ref_x_px", "ref_y_px"}.issubset(leitor.fieldnames or [])
        eixo, resultado = "", ""
        for linha in leitor:
            t = float(linha["t_s"])
            if not np.isfinite(t):
                raise ValueError("CSV com tempo invalido.")
            eixo = linha["eixo"] or eixo
            resultado = linha["resultado"] or resultado
            if linha["evento"] == "quadro":
                x, y = (float(linha["x_px"]), float(linha["y_px"])) if linha["valido"] == "1" else (np.nan, np.nan)
                ref = tuple(float(linha[coluna]) if linha[coluna] else np.nan
                            for coluna in ("ref_x_px", "ref_y_px")) if tem_ref else (np.nan, np.nan)
                quadros.append((t, x, y, *ref))
            elif linha["evento"] == "serial":
                serial.append((t, float(linha["freq_x_hz"]), float(linha["freq_y_hz"])))
    if not quadros:
        raise ValueError("CSV sem quadros da camera.")
    quadros = np.array(sorted(quadros, key=lambda item: item[0]))
    serial = np.array(sorted(serial, key=lambda item: item[0])).reshape(-1, 3)
    if not np.isfinite(serial).all():
        raise ValueError("CSV com comando serial invalido.")
    return Ensaio(caminho, quadros[:, 0], quadros[:, 1:3], serial[:, 0], serial[:, 1:],
                  eixo, resultado, quadros[:, 3:5] if tem_ref else None)


def pulsos_acumulados(ensaio, eixo, tempo):
    ts = ensaio.tempo_serial
    if not len(ts):
        return np.zeros_like(tempo)
    u = ensaio.frequencia[:, eixo]
    area = np.r_[0, np.cumsum(np.diff(ts) * u[:-1])]
    indices = np.maximum(np.searchsorted(ts, tempo, side="right") - 1, 0)
    return np.where(tempo >= ts[0], area[indices] + u[indices] * (tempo - ts[indices]), 0)


def origem(ensaio):
    referencia = ensaio.posicao if ensaio.pulso is None else ensaio.posicao[ensaio.tempo < ensaio.pulso]
    validas = referencia[np.isfinite(referencia).all(axis=1)]
    if not len(validas):
        validas = ensaio.posicao[np.isfinite(ensaio.posicao).all(axis=1)][:1]
    return np.median(validas, axis=0) if len(validas) else np.zeros(2)


def estimar(ensaio):
    t0 = ensaio.pulso
    if t0 is None or ensaio.eixo not in ("X", "Y") or ensaio.resultado != "concluido":
        return None
    eixo = "XY".index(ensaio.eixo)
    validas = np.isfinite(ensaio.posicao[:, eixo])
    t, pos = ensaio.tempo[validas], ensaio.posicao[validas, eixo]
    antes = t < t0
    durante = np.abs(ensaio.frequencia[:, eixo]) > 0
    if not durante.any() or not np.any((ensaio.tempo_serial > t0) & ~durante):
        return None
    tf = ensaio.tempo_serial[np.flatnonzero((ensaio.tempo_serial > t0) & ~durante)[0]]
    if antes.sum() < 3 or ((t >= t0) & (t <= tf)).sum() < 5 or (t > tf).sum() < 3:
        return None

    y = pos - np.median(pos[antes])
    ruido = float(1.4826 * np.median(np.abs(y[antes])))
    limite_huber = max(0.15, 2.5 * ruido)
    passo = np.median(np.diff(t))
    atraso_max = min(5.0, (tf - t0) / 2)
    melhor = None
    for atraso in np.linspace(0, atraso_max, min(201, max(2, int(np.ceil(atraso_max / max(passo / 4, 0.001))) + 1))):
        q = pulsos_acumulados(ensaio, eixo, t - atraso)
        norma = q @ q
        if norma == 0:
            continue
        ganho = (q @ y) / norma
        for _ in range(20):
            erro = np.abs(y - ganho * q)
            pesos = limite_huber / np.maximum(limite_huber, erro)
            novo_ganho = (q @ (pesos * y)) / (q @ (pesos * q))
            if abs(novo_ganho - ganho) <= 1e-9:
                ganho = novo_ganho
                break
            ganho = novo_ganho

        erro = np.abs(y - ganho * q)
        quadratico = np.minimum(erro, limite_huber)
        perda = np.sum(0.5 * quadratico ** 2 + limite_huber * (erro - quadratico))
        if melhor is None or perda < melhor[0]:
            melhor = (perda, ganho, atraso, erro, np.ptp(ganho * q))
    if melhor is None:
        return None

    _, ganho, atraso, erro, amplitude = melhor
    sse = erro @ erro
    variacao = np.sum((y - y.mean()) ** 2)
    r2 = 1 - sse / variacao if variacao > 0 else np.nan
    snr = float(amplitude / ruido) if ruido else (np.inf if amplitude else 0.0)
    avisos = []
    if snr < 3 or not np.isfinite(r2) or r2 < 0.6:
        avisos.append("Ajuste fraco: nao trate K e L como conclusivos")
    if np.isclose(atraso, atraso_max):
        avisos.append("L atingiu o limite da busca")
    return Modelo(ensaio.eixo, ganho, atraso, np.sqrt(sse / len(t)), r2, ruido, snr,
                  tuple(avisos), int(np.count_nonzero(erro > limite_huber)))


def curva_modelo(ensaio, modelo):
    eixo = "XY".index(modelo.eixo)
    return modelo.ganho * pulsos_acumulados(ensaio, eixo, ensaio.tempo - modelo.atraso)


def criar_figura(ensaio, modelo=None, referencia=None, tamanho=(11.8, 7.1)):
    from matplotlib.figure import Figure

    fig = Figure(figsize=tamanho, dpi=140, layout="constrained")
    comando, posicao = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [1, 2]})
    t0 = ensaio.pulso if ensaio.pulso is not None else 0
    fig.suptitle(f"{ensaio.caminho.name}  |  {ensaio.resultado}", fontsize=12)
    if len(ensaio.tempo_serial):
        ts = ensaio.tempo_serial - t0
        for i, (eixo, cor) in enumerate(zip("XY", ("#166ab3", "#aa4d13"))):
            comando.step(ts, ensaio.frequencia[:, i], where="post", label=eixo, color=cor)
        comando.legend(loc="upper right")
    else:
        comando.text(.5, .5, "Sem envios seriais registrados", transform=comando.transAxes, ha="center")
    deslocamento = ensaio.posicao - origem(ensaio)
    for i, (eixo, cor) in enumerate(zip("XY", ("#166ab3", "#aa4d13"))):
        posicao.plot(ensaio.tempo - t0, deslocamento[:, i], ".-", color=cor,
                     markersize=3, linewidth=0.9, label=f"{eixo} medido")
    if modelo:
        posicao.plot(ensaio.tempo - t0, curva_modelo(ensaio, modelo), "--", color="#157254",
                     label=f"{modelo.eixo} ajustado (Huber)")
        resumo = (f"K = {modelo.ganho:.5f} px/pulso  |  L = {modelo.atraso * 1000:.0f} ms  |  "
                  f"R² = {modelo.r2:.2f}  |  RMSE = {modelo.rmse:.2f} px  |  "
                  f"ruído inicial robusto = {modelo.ruido:.2f} px  |  pontos com peso reduzido = {modelo.amostras_atenuadas}")
        if modelo.avisos:
            resumo += "\n" + "  |  ".join(modelo.avisos)
        posicao.set_title(resumo, fontsize=9, color="#9a3d12" if modelo.avisos else "#333333")
    if referencia:
        curva = curva_modelo(ensaio, referencia)
        eixo = "XY".index(referencia.eixo)
        erro = deslocamento[:, eixo] - curva
        erro = erro[np.isfinite(erro)]
        if len(erro):
            posicao.plot(ensaio.tempo - t0, curva, ":", color="#7145a0",
                         label=f"{referencia.eixo} de outro ensaio (RMSE {np.sqrt(np.mean(erro ** 2)):.2f} px)")
    for ax in (comando, posicao):
        ax.grid(alpha=.25)
        if ensaio.pulso is not None:
            ax.axvline(0, color="#888888", linewidth=.7)
    comando.set_ylabel("Comando (Hz)")
    posicao.set_ylabel("Deslocamento (px)")
    posicao.set_xlabel("Tempo desde o início do pulso (s)" if ensaio.pulso is not None else "Tempo desde o início do registro (s)")
    posicao.legend(loc="best", fontsize=8)
    return fig


def figura_marcadores(ensaio, tamanho):
    from matplotlib.figure import Figure

    ref = ensaio.posicao_ref
    if ref is None:
        raise ValueError("CSV antigo. Grave um novo ensaio com os dois ArUcos visiveis.")
    pareados = np.isfinite(ensaio.posicao).all(axis=1) & np.isfinite(ref).all(axis=1)
    if not pareados.any():
        raise ValueError("Nenhum quadro com os dois ArUcos visiveis ao mesmo tempo.")

    t0 = ensaio.pulso if ensaio.pulso is not None else 0
    base = pareados if ensaio.pulso is None else pareados & (ensaio.tempo < t0)
    if not base.any():
        base = np.flatnonzero(pareados)[:1]
    eixo = ensaio.posicao - np.median(ensaio.posicao[base], axis=0)
    fixo = ref - np.median(ref[base], axis=0)
    relativo = eixo - fixo
    relativo[~pareados] = np.nan

    fig = Figure(figsize=tamanho, dpi=140, layout="constrained")
    fig.suptitle(f"Diagn?stico dos ArUcos | {pareados.sum()}/{len(pareados)} quadros com os dois marcadores")
    for i, ax in enumerate(fig.subplots(2, 1, sharex=True)):
        for curva, nome, cor in (
            (eixo, "Eixo", "#166ab3"),
            (fixo, "Refer?ncia fixa", "#aa4d13"),
            (relativo, "Eixo ? refer?ncia", "#157254"),
        ):
            ax.plot(ensaio.tempo - t0, curva[:, i], ".-", markersize=3,
                    linewidth=0.9, color=cor, label=nome)
        ax.set_ylabel(f"Deslocamento {'XY'[i]} (px)")
        ax.grid(alpha=.25)
        if ensaio.pulso is not None:
            ax.axvline(0, color="#888888", linewidth=.7)
        ax.legend(loc="best", fontsize=8)
    fig.axes[-1].set_xlabel("Tempo desde o in?cio do pulso (s)" if ensaio.pulso is not None
                            else "Tempo desde o in?cio do registro (s)")
    return fig


def figura_malha_fechada(ensaio, tamanho):
    from matplotlib.figure import Figure

    fig = Figure(figsize=tamanho, dpi=140, layout="constrained")
    pos, erro, cmd = fig.subplots(3, 1, sharex=True)
    kp, ki, kd = ensaio.ganhos
    fig.suptitle(f"{ensaio.caminho.name} | {ensaio.resultado} | "
                 f"Kp={kp:g}  Ki={ki:g}  Kd={kd:g}", fontsize=11)
    quadros, comandos = ensaio.quadros, ensaio.comandos
    fim = max(quadros[-1, 0] if len(quadros) else 0,
              comandos[-1, 0] if len(comandos) else 0, 0.1)
    for i, (eixo, cor) in enumerate(zip("XY", ("#166ab3", "#aa4d13"))):
        pos.plot([0, fim], [ensaio.referencia[i]] * 2, "--", color=cor, label=f"Referencia {eixo}")
        if len(quadros):
            pos.plot(quadros[:, 0], quadros[:, i + 1], color=cor, label=f"{eixo} medido")
        if ensaio.referencia[i] != 0 and len(quadros):
            erro.plot(quadros[:, 0], quadros[:, i + 3], color=cor, label=f"{eixo} filtrado")
        if len(comandos):
            cmd.step(comandos[:, 0], comandos[:, i + 1], where="post", color=cor, label=eixo)
    for ax, titulo in zip((pos, erro, cmd), ("Posicao (mm)", "Erro PID (mm)", "Comando (Hz)")):
        ax.set_ylabel(titulo)
        ax.grid(alpha=.25)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="best", fontsize=8)
    cmd.set_xlabel("Tempo desde o inicio do degrau (s)")
    return fig


def selecionar_csv(pasta):
    from tkinter import Tk, filedialog
    raiz = Tk()
    try:
        raiz.withdraw()
        raiz.attributes("-topmost", True)
        return filedialog.askopenfilename(parent=raiz,
            initialdir=pasta if pasta.is_dir() else pasta.parent,
            filetypes=[("Ensaios CSV", "*.csv")], title="Abrir CSV de ensaio")
    finally:
        raiz.destroy()


def executar_analise(janela, painel):
    from painel import BG, MUTED, TEXT, label

    ensaio = modelo = referencia = None
    marcadores = False
    erro = ""
    tela = None
    tecla = ord("o")
    while True:
        if tecla == 27:
            return False
        if tecla in (ord("q"), ord("Q")) or not janela_aberta(janela):
            return True
        if tecla in (ord("o"), ord("O"), ord("f"), ord("F"), ord("v"), ord("V")):
            validacao = tecla in (ord("v"), ord("V"))
            try:
                if validacao and ensaio is None:
                    raise ValueError("Abra primeiro o ensaio a validar.")
                if validacao and isinstance(ensaio, EnsaioMalhaFechada):
                    raise ValueError("A validacao de modelo usa ensaios em malha aberta.")
                pasta = PASTA_GANHOS if tecla in (ord("f"), ord("F")) else PASTA_ENSAIOS
                caminho = selecionar_csv(pasta)
                if caminho:
                    outro = ler_ensaio(caminho)
                    fechada = isinstance(outro, EnsaioMalhaFechada)
                    if validacao and fechada:
                        raise ValueError("Selecione um ensaio em malha aberta para validar.")
                    ajuste = None if fechada else estimar(outro)
                    if validacao:
                        if outro.caminho.resolve() == ensaio.caminho.resolve():
                            raise ValueError("Escolha um CSV diferente para validar.")
                        if ensaio.pulso is None or ajuste is None or ajuste.eixo != ensaio.eixo:
                            raise ValueError("Escolha um ensaio completo do mesmo eixo com modelo estimavel.")
                        if ajuste.avisos:
                            raise ValueError("O ensaio de referencia gerou um ajuste fraco ou inconclusivo.")
                        referencia = ajuste
                    else:
                        ensaio, modelo, referencia = outro, ajuste, None
                        marcadores = False
                    erro = ""
            except (OSError, ValueError, TypeError, csv.Error, ImportError, RuntimeError) as exc:
                erro = str(exc)
            tela = None
        if tecla in (ord("d"), ord("D")) and isinstance(ensaio, Ensaio):
            marcadores = not marcadores
            erro = ""
            tela = None
        if tela is None:
            w, h = painel.width, painel.height
            tela = np.full((h, w, 3), BG, dtype=np.uint8)
            if ensaio is not None:
                try:
                    from matplotlib.backends.backend_agg import FigureCanvasAgg
                    tamanho = ((w - 24) / 140, (h - 80) / 140)
                    if isinstance(ensaio, EnsaioMalhaFechada):
                        fig = figura_malha_fechada(ensaio, tamanho)
                    else:
                        if marcadores:
                            try:
                                fig = figura_marcadores(ensaio, tamanho)
                            except ValueError as exc:
                                erro = str(exc)
                                marcadores = False
                        if not marcadores:
                            fig = criar_figura(ensaio, modelo, referencia, tamanho)
                    canvas = FigureCanvasAgg(fig)
                    canvas.draw()
                    grafico = cv2.cvtColor(np.asarray(canvas.buffer_rgba()), cv2.COLOR_RGBA2BGR)
                    gh, gw = grafico.shape[:2]
                    tela[10:10 + gh, 12:12 + gw] = grafico
                except ImportError:
                    erro = "Instale matplotlib para exibir as curvas."
            aviso = erro or ("Sem modelo estimavel para este registro."
                             if isinstance(ensaio, Ensaio) and modelo is None and not marcadores else "")
            if aviso:
                label(tela, aviso, 18, h - 43, .53, TEXT)
            label(tela, "O abrir CSV  |  F testes de ganhos  |  D marcadores  |  V validar  |  ESC voltar  |  F11 tela cheia  |  M minimizar  |  Q fechar",
                  18, h - 16, .46, MUTED)
        cv2.imshow(janela, tela)
        tecla = cv2.waitKeyEx(1)
        if janela_aberta(janela):
            atalho_janela(janela, tecla)

