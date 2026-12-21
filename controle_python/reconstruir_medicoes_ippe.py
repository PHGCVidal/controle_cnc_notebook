from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from scipy.io import savemat
from tkinter import Tk, filedialog

# Selecionar a pasta dos CSVs de identificacao
root = Tk()
root.withdraw()

pasta = filedialog.askdirectory(
    title="Selecione a pasta dos CSVs de malha aberta"
)

root.destroy()

if not pasta:
    raise RuntimeError("Nenhuma pasta selecionada.")

BASE = Path(pasta)

ARQUIVOS = {
    "X_est": "20261214_190603_641462_pulso.csv",
    "X_val": "20261214_191012_408257_pulso.csv",
    "Y_est": "20261214_190707_836184_pulso.csv",
    "Y_val": "20261214_190910_016570_pulso.csv",
}

# Calibracao original da camera
CAM = np.array([
    [879.76488, 0, 313.06010],
    [0, 880.96040, 252.01975],
    [0, 0, 1]
], dtype=np.float32)

DIST = np.array([
    0.05604,
    -0.03711,
    0.00483,
    -0.00307,
    -0.84138
], dtype=np.float32)

# Marcador de 42 mm
OBJ = np.array([
    [-21, 21, 0],
    [21, 21, 0],
    [21, -21, 0],
    [-21, -21, 0]
], dtype=np.float32)

OFFSET = np.array([0, 28, 0], dtype=np.float32)

TS = 0.05

out = {"Ts": TS}

for nome, arquivo in ARQUIVOS.items():

    d = pd.read_csv(BASE / arquivo)

    assert (d.resultado == "concluido").all(), arquivo

    q = d[
        (d.evento == "quadro") &
        (d.valido == 1)
    ].copy()

    c = (
        d[d.evento == "serial"]
        .sort_values("t_s")
        .drop_duplicates("t_s", keep="last")
    )

    eixo = "xy".index(nome[0].lower())

    cols = [
        f"eixo_canto{i}_{k}_px"
        for i in range(1, 5)
        for k in "xy"
    ]

    q = (
        q.dropna(subset=cols)
        .sort_values("t_s")
        .drop_duplicates("t_s", keep="last")
    )

    P = []
    px = []
    keep = []

    cantos = q[cols].to_numpy(
        np.float32
    ).reshape(-1, 4, 2)

    for j, cor in enumerate(cantos):

        ok, rvec, tvec = cv2.solvePnP(
            OBJ,
            cor,
            CAM,
            DIST,
            flags=cv2.SOLVEPNP_IPPE_SQUARE
        )

        if not ok:
            continue

        R = cv2.Rodrigues(rvec)[0]

        p = R @ OFFSET + tvec.ravel()

        if p[2] <= 0 or not np.isfinite(p).all():
            continue

        proj = cv2.projectPoints(
            p.reshape(1, 3),
            np.zeros(3),
            np.zeros(3),
            CAM,
            DIST
        )[0].reshape(2)

        P.append(p)
        px.append(proj)
        keep.append(j)

    q = q.iloc[keep]

    P = np.array(P)
    px = np.array(px, dtype=np.float32)

    norm = cv2.undistortPoints(
        px.reshape(-1, 1, 2),
        CAM,
        DIST
    ).reshape(-1, 2)

    # Origem antes do pulso
    pre = q.fase.to_numpy() == "antes"

    assert pre.any(), arquivo

    origem = np.median(norm[pre], axis=0)

    # Reconstrucao da posicao em milimetros
    y = (
        norm[:, eixo] - origem[eixo]
    ) * P[:, 2]

    y -= np.median(y[pre])

    # Reamostragem uniforme
    t = q.t_s.to_numpy()

    tt = np.arange(0, t[-1], TS)

    tc = c.t_s.to_numpy()

    uc = c[
        f'freq_{"xy"[eixo]}_hz'
    ].to_numpy()

    u = np.r_[0, uc][
        np.searchsorted(tc, tt, side="right")
    ]

    out[nome] = {
        "t": tt[:, None],
        "y": np.interp(tt, t, y)[:, None],
        "u": u[:, None]
    }

    print(
        nome,
        "| Quadros validos:", len(t),
        "| Amostras:", len(tt)
    )

# Salvar na mesma pasta deste script
destino = (
    Path(__file__).resolve().parent
    / "dados_revisao_ippe.mat"
)

savemat(destino, out)

print("\nRECONSTRUCAO CONCLUIDA")
print("Arquivo salvo em:", destino)