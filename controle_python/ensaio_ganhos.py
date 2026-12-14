import csv
from datetime import datetime
from pathlib import Path


PASTA_GANHOS = Path(__file__).resolve().parent / "ensaios_ganhos"


class EnsaioGanhos:
    def __init__(self):
        self.configurando = False
        self.eixo = 0
        self.degrau = -5.0
        self.origem = None
        self.inicio = 0.0
        self.ganhos = (0.0, 0.0, 0.0)
        self.linhas = []
        self.comando = (0.0, 0.0)
        self.mensagem = ""
        self.pasta_csv = None

    @property
    def ativo(self):
        return self.origem is not None

    @property
    def referencia(self):
        return (self.degrau, 0.0) if self.eixo == 0 else (0.0, self.degrau)

    @property
    def tolerancia_mm(self):
        return 0.02 * abs(self.degrau)

    def iniciar(self, origem, agora, ganhos):
        self.configurando = False
        self.origem = origem.copy()
        self.inicio = agora
        self.ganhos = ganhos
        self.linhas = []
        self.comando = (0.0, 0.0)
        self.pasta_csv = None

    def registrar(self, evento, agora, deslocamento=("", ""), erro=("", "")):
        self.linhas.append((evento, agora - self.inicio, *self.referencia,
                            *deslocamento, *erro, *self.comando, *self.ganhos))

    def concluir(self, resultado):
        self.origem = None
        pasta = PASTA_GANHOS
        nome = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_ganhos.csv"
        try:
            pasta.mkdir(exist_ok=True)
            with (pasta / nome).open("x", newline="", encoding="utf-8") as arquivo:
                writer = csv.writer(arquivo)
                writer.writerow(("evento", "t_s", "ref_x_mm", "ref_y_mm", "x_mm", "y_mm",
                                 "erro_x_mm", "erro_y_mm", "freq_x_hz", "freq_y_hz",
                                 "kp", "ki", "kd", "tolerancia_mm", "resultado"))
                writer.writerows((*linha, self.tolerancia_mm, resultado) for linha in self.linhas)
            self.pasta_csv = pasta
            self.mensagem = f"{resultado}: {nome}"
            print(f"Teste de ganhos: {resultado} | {pasta / nome}")
        except OSError as erro:
            self.mensagem = f"Falha ao salvar: {erro}"

