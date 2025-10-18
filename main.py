import numpy as np

class MLP:
    def __init__(self):
        pass

    # Função de treinamento da rede
    def treinar(self, entradas, saidas, taxa_aprendizado, epocas):
        self.entradas = entradas
        self.saidas = saidas
        self.alpha = taxa_aprendizado
        self.epocas = epocas

        # Inicializa pesos e bias com valores aleatórios
        w11 = np.random.uniform(0, 1)
        w12 = np.random.uniform(0, 1)
        w21 = np.random.uniform(0, 1)
        w22 = np.random.uniform(0, 1)
        wh1 = np.random.uniform(0, 1)
        wh2 = np.random.uniform(0, 1)
        b1 = np.random.uniform(0, 1)
        b2 = np.random.uniform(0, 1)
        b3 = np.random.uniform(0, 1)

        # Laço de repetição para treinar o modelo
        for i in range(epocas):
            for j in range(len(entradas)):
                # Cálculo da camada oculta (usando função sigmóide)
                h1 = 1 / (1 + np.exp(-((entradas[j][0] * w11) + (entradas[j][1] * w21) + b1)))
                h2 = 1 / (1 + np.exp(-((entradas[j][0] * w12) + (entradas[j][1] * w22) + b2)))

                # Cálculo da saída
                y = 1 / (1 + np.exp(-((h1 * wh1) + (h2 * wh2) + b3)))

                # Erro entre o valor esperado e o obtido
                erro = saidas[j][0] - y

                # Cálculo das derivadas (ajuste dos pesos)
                derivada_y = y * (1 - y) * erro
                derivada_h1 = h1 * (1 - h1) * wh1 * derivada_y
                derivada_h2 = h2 * (1 - h2) * wh2 * derivada_y

                # Atualização dos pesos e bias
                w11 += self.alpha * derivada_h1 * entradas[j][0]
                w12 += self.alpha * derivada_h2 * entradas[j][0]
                w21 += self.alpha * derivada_h1 * entradas[j][1]
                w22 += self.alpha * derivada_h2 * entradas[j][1]
                wh1 += self.alpha * derivada_y * h1
                wh2 += self.alpha * derivada_y * h2
                b1 += self.alpha * derivada_h1
                b2 += self.alpha * derivada_h2
                b3 += self.alpha * derivada_y

        # Retorna todos os pesos e bias já ajustados
        return w11, w12, w21, w22, wh1, wh2, b1, b2, b3

    # Função para testar o modelo com novos valores
    def prever(self, pesos, x1, x2):
        h1 = 1 / (1 + np.exp(-((x1 * pesos[0]) + (x2 * pesos[2]) + pesos[6])))
        h2 = 1 / (1 + np.exp(-((x1 * pesos[1]) + (x2 * pesos[3]) + pesos[7])))
        saida = 1 / (1 + np.exp(-((h1 * pesos[4]) + (h2 * pesos[5]) + pesos[8])))

        # Se a saída for maior que 0.5, retorna 1, senão retorna 0
        return 1 if saida > 0.5 else 0



if __name__ == "__main__":
    # Tabela verdade da porta XOR
    entradas = [[0, 0], [0, 1], [1, 0], [1, 1]]
    saidas = [[0], [1], [1], [0]]

    # Criação do modelo
    mlp = MLP()

    # Treinamento com taxa de aprendizado de 5% e 10.000 épocas
    pesos_treinados = mlp.treinar(entradas, saidas, taxa_aprendizado=0.05, epocas=10000)

    # Testando todas as possibilidades
    print("RESULTADOS DO TREINAMENTO PARA A PORTA XOR:\n")
    for i in range(len(entradas)):
        x1, x2 = entradas[i]
        resultado = mlp.prever(pesos_treinados, x1, x2)
        print(f"Entrada: {x1}, {x2} -> Esperado: {saidas[i][0]} | Obtido: {resultado}")
