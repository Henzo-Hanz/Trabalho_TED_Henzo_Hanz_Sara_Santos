# Importa a biblioteca pandas para trabalhar com tabelas (DataFrames)
import pandas as pd
import random

# Importa funções de Machine Learning do scikit-learn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

def retorna_valor(valor):
    try:
        if valor==1:
            return "\033[1;102;92mAprovado\033[0m"
        elif valor==0:
            return "\033[1;101;91mReprovado\033[0m"
    except:
        return"erro de retorno,checar o código!"
    

# ====================================================
# 1. CRIANDO UM BANCO DE DADOS SIMULADO
# ====================================================

# Criamos um dicionário com dados fictícios de alunos 
dados = {
    "horas_estudo": [2, 5, 1, 7, 8, 3, 10, 6, 4, 9],
    "faltas":       [10, 3, 12, 2, 1, 8, 0, 4, 6, 1],
    "nota_exercicios": [5, 7, 4, 8, 9, 6, 10, 7, 6, 9],
    "aprovado": [0, 1, 0, 1, 1, 0, 1, 1, 0, 1]  
}

# Transformamos esse dicionário em uma tabela pandas
df = pd.DataFrame(dados)

print("\033[7mBase de dados:\033[0m")
print("\033[7m", df, "\033[0m")

# === Gerar DataFrame com valores individuais menores que os originais (quando possível)
# df_menor = df.copy()
# def menor_valor(v):
#     try:
#         if isinstance(v, (int, float)):
#             if v > 0:
#                 return random.randint(0, int(v) - 1)
#             else:
#                 return 0
#     except:
#         pass
#     return v

# for col in ["horas_estudo", "faltas", "nota_exercicios", "aprovado"]:
#     df_menor[col] = df[col].apply(menor_valor)

#print('\nDataFrame com valores menores (quando possível):')
#para eventual conferência
#print(df_menor)

# ====================================================
# 2. SEPARANDO ENTRADAS (X) E RESPOSTAS (y)
# ====================================================

# X = tudo que o modelo usa para aprender
X = df[["horas_estudo", "faltas", "nota_exercicios"]]

# y = o que queremos prever (aprovado ou não)
y = df["aprovado"]

# ====================================================
# 3. DIVIDINDO EM TREINO E TESTE
# ====================================================

# 70% para treino e 30% para teste
X_treino, X_teste, y_treino, y_teste = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# ====================================================
# 4. CRIANDO O MODELO DE IA
# ====================================================

# Criamos o modelo de Regressão Logística
modelo = LogisticRegression()

# Treinamos o modelo com os dados de treino
modelo.fit(X_treino, y_treino)

# ====================================================
# 5. TESTANDO A IA
# ====================================================

# O modelo tenta prever o resultado dos dados de teste
previsoes = modelo.predict(X_teste)

# Calcula o quanto o modelo acertou
acuracia = accuracy_score(y_teste, previsoes)

print("\033[94m\n Acurácia do modelo:", acuracia*100, "%\033[0m")

# ====================================================
# 6. FAZENDO UMA PREVISÃO REAL 
# ====================================================

# Novo aluno:
# Estuda 6 horas, teve 2 faltas e tirou 8 nos exercícios
novo_aluno = pd.DataFrame([[6, 2, 8]], columns=["horas_estudo", "faltas", "nota_exercicios"])

resultado = modelo.predict(novo_aluno)
print("\n O aluno provavelmente",retorna_valor(resultado))