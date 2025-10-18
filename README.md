# Perceptron Multicamadas - Porta Lógica XOR
 
O objetivo da atividade é criar uma rede neural simples, Perceptron Multicamadas, em Python que consiga aprender a porta lógica XOR.

---

## O que o código faz

O código cria uma rede neural do zero, sem usar bibliotecas prontas, só o `numpy` para fazer cálculos.  
Ela é treinada com os dados da porta XOR, que são:

| Entrada | Saída esperada |
|----------|----------------|
| 0, 0     | 0 |
| 0, 1     | 1 |
| 1, 0     | 1 |
| 1, 1     | 0 |

Depois do treinamento, o programa testa todas essas possibilidades e mostra no terminal o resultado esperado e o resultado que a rede aprendeu.

---

## Como executar

1. Tenha o Python 3 instalado no computador.
2. Baixe o arquivo `mlp_xor.py`.
3. Abra o terminal na pasta onde o arquivo está salvo.
4. Execute o comando:

```bash
python mlp_xor.py
