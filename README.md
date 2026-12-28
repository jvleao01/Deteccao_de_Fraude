# Detecção de fraude em cartão de crédito

Modelos em Python que identificam fraudes em transações reais de cartão de crédito. O modelo escolhido, um XGBoost, **encontrou 76 das 95 fraudes do teste (recall de 80,0%), com 15 alarmes falsos em 56.746 transações**.

Código, tabelas e gráficos: [deteccao_fraude.ipynb](deteccao_fraude.ipynb)

## O problema

A [base](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv) tem 284.807 transações e só 492 fraudes (0,17%). Um modelo que responde "não é fraude" para tudo acerta 99,8% das vezes e não encontra nenhuma fraude. Por isso, a acurácia não serve para avaliar, e o foco vai para a classe de fraude:

- **Recall:** das fraudes reais, quantas foram encontradas.
- **Precisão:** das transações marcadas como fraude, quantas eram mesmo.
- **F1:** equilíbrio entre as duas.
- **PR-AUC:** resume a curva de precisão e recall em todos os limiares.

## Preparação dos dados

1. Removi 1.081 linhas duplicadas (19 fraudes) antes da separação, para a mesma transação não aparecer no treino e no teste.
2. Criei `Log_Amount` com `np.log1p`, para reduzir o efeito dos valores muito altos.
3. Troquei `Time` por `Hora`, a posição no ciclo de 24 horas.
4. Separei 80% para treino e 20% para teste, com `stratify`.
5. Coloquei o `StandardScaler` dentro do `Pipeline`, para ele aprender só com os dados de treino.

## Comparação entre os modelos

Resultados da classe de fraude na validação cruzada do treino, com limiar de 0,5:

| Modelo | Recall | Precisão | F1 | PR-AUC | Alarmes falsos |
|---|---:|---:|---:|---:|---:|
| Regressão logística | 90,7% | 5,5% | 0,104 | 0,742 | 5.864 |
| Random Forest | 82,0% | 83,8% | 0,829 | 0,828 | 60 |
| **XGBoost** | 82,3% | 88,6% | 0,853 | 0,850 | 40 |
| XGBoost ajustado (`GridSearchCV`) | 84,4% | 78,0% | 0,811 | 0,838 | 90 |

A regressão logística encontra mais fraudes, mas só 1 em cada 18 alertas dela é fraude de verdade.

![Curvas de precisão e recall e curva ROC](imagens/curvas_validacao.png)

Também comparei formas de tratar o desbalanceamento no XGBoost:

| Técnica | Recall | Precisão | Alarmes falsos |
|---|---:|---:|---:|
| Sem ajuste | 78,3% | 94,0% | 19 |
| **Peso na fraude** | 82,3% | 88,6% | 40 |
| Undersampling | 91,0% | 4,0% | 8.276 |
| Oversampling | 82,3% | 88,1% | 42 |

## Limiar de decisão

A regra foi buscar o **maior recall com precisão de pelo menos 80%**. Esses 80% são uma suposição minha: num caso real, o número viria do custo de revisar um alerta comparado ao de perder uma fraude.

O XGBoost inicial venceu, com **limiar de 0,254**. Na validação:

| Limiar | Recall | Precisão | Alarmes falsos |
|---|---:|---:|---:|
| 0,5 | 82,3% | 88,6% | 40 |
| 0,3 | 83,3% | 85,4% | 54 |
| **0,254** | 84,1% | 84,6% | 58 |

## Resultado no teste

O teste só foi usado depois de escolher o modelo e o limiar.

| Recall | Precisão | F1 | Fraudes encontradas | Alarmes falsos |
|---:|---:|---:|---:|---:|
| 80,0% | 83,5% | 0,817 | 76 de 95 | 15 |

Com só 95 fraudes no teste, a margem é larga: o intervalo de 95% do recall vai de 70,9% a 86,8%. No teste, o limiar de 0,3 encontraria as mesmas 76 fraudes com 13 alarmes falsos. Mantive a escolha, porque ajustar o limiar pelo teste daria um resultado otimista.

![Matriz de confusão e curva de precisão e recall no teste](imagens/avaliacao_teste.png)

## O que o SHAP mostrou

- **V14 é a variável que mais pesa**, seguida por V12, V10 e V4 nas fraudes.
- Valores baixos de V14, V12 e V10 e valores altos de V4 empurram a nota para fraude.
- Na [fraude encontrada com a maior nota](imagens/shap_fraude_encontrada.png), essas quatro variáveis apontaram na mesma direção.
- Na [fraude perdida com a menor nota](imagens/shap_fraude_perdida.png), só V4 parecia suspeito. As outras tinham valores típicos de transação normal.

O SHAP explica a decisão do modelo, não a causa da fraude. V1 a V28 passaram por PCA, então não dá para saber o que cada uma representa.

![Resumo do SHAP](imagens/shap_geral.png)

## O que mudei em relação à Expert

Segui o caminho da Expert (explorar, preparar, treinar, avaliar, ajustar e explicar) e acrescentei:

- remoção das duplicatas antes da separação;
- variável `Hora` no lugar de `Time`;
- escolha do modelo e do limiar por validação cruzada, deixando o teste para o final;
- limiar definido por uma regra de precisão mínima, comparado com 0,5 e 0,3;
- comparação entre peso, undersampling e oversampling;
- Random Forest também em `Pipeline` com ajuste de limiar;
- SHAP de uma fraude perdida, além de uma encontrada.

## Limitações

- A base cobre só dois dias.
- A separação foi aleatória. Em produção, o modelo prevê transações futuras, o que costuma ser mais difícil.
- Não há identificação do cartão ou do cliente, então não dá para usar o histórico de cada um.

## Como executar

No Google Colab, abra o notebook e execute todas as células. Se faltar alguma biblioteca, use a linha de instalação comentada na primeira célula de código.

No computador, com Python 3.13:

```bash
pip install -r requirements.txt
```

Depois, abra `deteccao_fraude.ipynb` no VS Code ou no Jupyter. A execução levou cerca de 7 minutos em um notebook com 8 GB de RAM. O dataset é lido direto pelo link, então não precisa ser baixado.
