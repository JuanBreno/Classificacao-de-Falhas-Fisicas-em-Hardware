# Classificação Automatizada de Falhas Físicas em Placas de Circuito Impresso Utilizando Visão Computacional e Redes Neurais Convolucionais

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Tema](https://img.shields.io/badge/Tema%201-Classifica%C3%A7%C3%A3o%20de%20Imagens-2ea44f)
![Normas](https://img.shields.io/badge/Formata%C3%A7%C3%A3o-ABNT-lightgrey)

> **Trabalho da Unidade III — Disciplina: Aprendizado Profundo (2026.2)**  
> **Autor:** Juan Breno de Araújo Silva  
> **Categoria:** Tema 1 — Classificação de Imagens (*Image Classification*)  
> **Dataset:** [PKU-Market-PCB (`akhatova/pcb-defects`)](https://www.kaggle.com/datasets/akhatova/pcb-defects)
> Link do código no Colab: https://colab.research.google.com/drive/1R-6C6_ANE3ZhiI8dpoqBl5ElV8K2zoaB?usp=sharing

---

## 1 INTRODUÇÃO

A integridade física das Placas de Circuito Impresso (*Printed Circuit Boards* — PCBs) é um requisito crítico para a confiabilidade elétrica e operacional de sistemas eletrônicos. Defeitos micrométricos nas trilhas de cobre ou nos furos de montagem comprometem a condutividade e originam falhas intermitentes ou curtos-circuitos em equipamentos finais (HUANG; WEI, 2019). Em linhas de manufatura, a inspeção visual realizada por operadores humanos apresenta baixa escalabilidade, fadiga cognitiva e elevada subjetividade.

Com o avanço do Aprendizado Profundo (*Deep Learning*), arquiteturas baseadas em Redes Neurais Convolucionais (*Convolutional Neural Networks* — CNNs) consolidaram-se como o estado da arte para Inspeção Óptica Automatizada (*Automated Optical Inspection* — AOI), extraindo representações espaciais hierárquicas diretamente dos pixels sem depender de descritores manuais rígidos (LECUN; BENGIO; HINTON, 2015).

### 1.1 Problema e Justificativa

Diante da necessidade de automatizar o controle de qualidade na fabricação de hardware, este trabalho aborda o seguinte problema: **como classificar automaticamente regiões de placas de circuito impresso em condições normais ou defeituosas a partir de imagens digitais, garantindo generalização para *layouts* de placas não vistos durante o treinamento?** A solução justifica-se pela redução de falhas humanas na inspeção óptica e pela viabilidade de implantação em sistemas industriais de verificação rápida.

### 1.2 Objetivos

* **Objetivo Geral:** Desenvolver, treinar e avaliar comparativamente modelos de Redes Neurais Convolucionais para a classificação multiclasse de falhas físicas em placas de circuito impresso.
* **Objetivos Específicos:**
  1. Extrair regiões de interesse (*Regions of Interest* — ROIs) centradas nas anotações de defeitos do conjunto PKU-Market-PCB e gerar amostras da classe `Normal` sem sobreposição espacial.
  2. Aplicar particionamento agrupado por identificador de placa (`board_id`) para eliminar vazamento de dados (*data leakage*) entre treino, validação e teste.
  3. Comparar o desempenho de uma rede convolucional treinada do zero (`CustomHardwareCNN`) frente a arquiteturas pré-treinadas via Transferência de Aprendizado (`ResNet-50` e `EfficientNet-B0`).
  4. Avaliar os modelos por métricas multiclasse robustas e interpretar visualmente o foco de atenção do classificador vencedor utilizando mapas Grad-CAM.

---

## 2 DESENVOLVIMENTO E METODOLOGIA

### 2.1 Conjunto de Dados e Extração de Recortes (*Patches*)

Utilizou-se a base pública **PKU-Market-PCB** (`akhatova/pcb-defects`), composta por 693 imagens de alta resolução derivadas de diferentes modelos de placas de circuito impresso, acompanhadas de anotações no formato Pascal VOC XML (HUANG; WEI, 2019). Como os defeitos ocupam regiões localizadas em placas extensas, formulou-se o problema como classificação de recortes (*patches*) de $224 \times 224$ pixels distribuídos em 7 classes mutuamente exclusivas, totalizando **3.646 amostras**:

| Classe | Descrição Técnica da Condição Física | Quantidade de *Patches* |
| :--- | :--- | :---: |
| `Normal` | Região íntegra da placa sem sobreposição com caixas de defeito ($\text{IoU} = 0$) | 693 |
| `Spurious_copper` | Resíduo metálico isolado próximo às trilhas condutoras | 503 |
| `Missing_hole` | Ausência de perfuração mecânica em ilha de solda | 497 |
| `Mouse_bite` | Descontinuidade dentada na borda da trilha de cobre | 492 |
| `Short` | Ponte condutora indevida conectando duas trilhas adjacentes | 491 |
| `Spur` | Protuberância pontiaguda de cobre projetada a partir da trilha | 488 |
| `Open_circuit` | Interrupção completa da continuidade elétrica da trilha | 482 |
| **Total** | **Conjunto completo extraído das 693 placas** | **3.646** |

### 2.2 Particionamento Sem Vazamento e Pré-Processamento

Em conjuntos industriais onde múltiplas imagens derivam de poucos *layouts* de circuito, uma divisão aleatória simples permite que recortes de uma mesma placa apareçam simultaneamente no treino e no teste, induzindo a memorização do padrão de fundo. Para eliminar esse viés, aplicou-se o algoritmo `GroupShuffleSplit` agrupado pelo identificador da placa (`board_id`), resultando em:

* **Treino:** 2.121 amostras (58,17%)
* **Validação:** 684 amostras (18,76%)
* **Teste:** 841 amostras (23,07%)

Durante o treinamento, aplicou-se aumento de dados (*Data Augmentation*) invariante à geometria de placas eletrônicas — espelhamentos horizontal e vertical ($p = 0{,}5$), rotações ortogonais múltiplas de $90^\circ$ e variações sutis de brilho, contraste e saturação — seguido de normalização pelos parâmetros estatísticos do ImageNet.

### 2.3 Arquiteturas e Protocolo Experimental

Foram avaliadas três arquiteturas sob idêntico protocolo de treinamento em GPU NVIDIA CUDA:

1. **`CustomHardwareCNN` (Baseline do zero):** CNN sequencial de 4 blocos convolucionais ($32 \rightarrow 64 \rightarrow 128 \rightarrow 256$ filtros $3 \times 3$) com *Batch Normalization*, ativação ReLU, *Max Pooling*, *Global Average Pooling* e camadas densas com *Dropout* ($0{,}35$ e $0{,}25$).
2. **`ResNet-50`:** arquitetura residual profunda de 50 camadas com conexões de atalho (*skip connections*) pré-treinada no ImageNet (HE et al., 2016) e cabeçalho ajustado com *Dropout* ($0{,}30$).
3. **`EfficientNet-B0`:** arquitetura baseada em blocos residuais invertidos (*MBConv*) e escalonamento composto pré-treinada no ImageNet (TAN; LE, 2019).

O treinamento foi conduzido por 15 épocas com *batch size* igual a 32, função de perda **Entropia Cruzada Ponderada** pelo inverso da frequência das classes com *Label Smoothing* ($\epsilon = 0{,}1$), otimizador **AdamW** ($\eta = 3 \times 10^{-4}$, *weight decay* $= 10^{-4}$) e agendador *Cosine Annealing*. Os pesos finais de cada arquitetura foram salvos na época de maior **Macro F1-Score na validação**.

---

## 3 RESULTADOS E DISCUSSÃO

### 3.1 Comparação Quantitativa entre Arquiteturas

A Tabela 1 apresenta o desempenho consolidado das três arquiteturas na validação e no conjunto de teste independente (841 recortes).

**Tabela 1 — Desempenho comparativo das arquiteturas no conjunto PKU-Market-PCB**

| Arquitetura | Parâmetros | Melhor Época (Val) | Val Macro-F1 | Test Accuracy | Test Macro-Precision | Test Macro-Recall | Test Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CustomHardwareCNN` | ~0,42 M | 15 | 0,3295 | 0,3175 | 0,2809 | 0,3126 | 0,2663 |
| `EfficientNet-B0` | ~4,02 M | 06 | 0,9971 | 0,9929 | 0,9937 | 0,9923 | 0,9930 |
| **`ResNet-50`** | **~23,52 M** | **12** | **1,0000** | **0,9976** | **0,9974** | **0,9979** | **0,9977** |

*Fonte: Elaborado pelo autor a partir dos experimentos executados (`outputs/metrics_report.json`).*

![Curvas de Treinamento e Validação](outputs/training_curves.png)

### 3.2 Desempenho por Classe do Modelo Vencedor (`ResNet-50`)

Selecionada pelo maior *Macro F1-Score* na validação (`1,0000`), a **`ResNet-50`** alcançou **99,76% de acurácia global** no conjunto de teste, classificando corretamente **839 de 841 amostras** (Tabela 2).

**Tabela 2 — Relatório de classificação por classe da `ResNet-50` no conjunto de teste**

| Classe | Precisão (*Precision*) | Revocação (*Recall*) | F1-Score | Suporte (Amostras) |
| :--- | :---: | :---: | :---: | :---: |
| `Normal` | 1,0000 | 0,9944 | 0,9972 | 180 |
| `Missing_hole` | 1,0000 | 1,0000 | 1,0000 | 110 |
| `Mouse_bite` | 0,9909 | 0,9909 | 0,9909 | 110 |
| `Open_circuit` | 0,9910 | 1,0000 | 0,9955 | 110 |
| `Short` | 1,0000 | 1,0000 | 1,0000 | 110 |
| `Spur` | 1,0000 | 1,0000 | 1,0000 | 110 |
| `Spurious_copper` | 1,0000 | 1,0000 | 1,0000 | 111 |
| **Média Macro / Total** | **0,9974** | **0,9979** | **0,9977** | **841** |

*Fonte: Elaborado pelo autor.*

![Matriz de Confusão do Melhor Modelo](outputs/confusion_matrix_best.png)

### 3.3 Análise Crítica e Interpretabilidade Visual

1. **Impacto da Transferência de Aprendizado:** Enquanto a `CustomHardwareCNN` treinada do zero obteve apenas `0,2663` de *Macro F1-Score* — colapsando na classe `Open_circuit` (`F1 = 0,0000`) devido ao volume reduzido de amostras para aprendizado de filtros finos em 15 épocas —, a `ResNet-50` e a `EfficientNet-B0` ultrapassaram **0,98 de Macro-F1 já na 3ª época**, comprovando a eficácia das representações visuais pré-treinadas no ImageNet.
2. **Generalização Entre Placas (*Cross-Board*):** Como o particionamento isolou placas distintas entre treino e teste, os resultados demonstram que os modelos pré-treinados aprenderam a morfologia intrínseca dos defeitos em vez de memorizar o traçado específico de cada placa.
3. **Compromisso Precisão vs. Custo Computacional:** A `ResNet-50` atingiu o menor erro absoluto (apenas 2 predições incorretas em 841 recortes), enquanto a `EfficientNet-B0` alcançou `0,9930` de *Macro F1-Score* com **aproximadamente 6 vezes menos parâmetros** (4,02 M contra 23,52 M), constituindo uma alternativa eficiente para dispositivos embarcados.
4. **Explicabilidade via Grad-CAM:** Os mapas de ativação Grad-CAM (SELVARAJU et al., 2017) confirmam qualitativamente que os gradientes de decisão concentram-se sobre as descontinuidades de cobre e ilhas de solda defeituosas, validando a coerência espacial do modelo.

![Explicabilidade Visual via Grad-CAM](outputs/gradcam_explanations.png)

---

## 4 LIMITAÇÕES E TRABALHOS FUTUROS

* **Localização Prévia de Recortes:** O classificador opera sobre recortes de $224 \times 224$ pixels; em linhas industriais contínuas, recomenda-se acoplá-lo a um detector de objetos em estágio único (como YOLOv8 ou RT-DETR) ou varredura por janela deslizante.
* **Diversidade de Substratos:** O PKU-Market-PCB possui iluminação controlada e máscaras de solda verdes; trabalhos futuros devem incorporar placas com diferentes cores de verniz e quantização INT8 via ONNX/TensorRT para inferência em tempo real.

---

## 5 CONCLUSÃO

O projeto atingiu os objetivos propostos ao implementar um pipeline completo, reprodutível e livre de vazamento de dados para classificação automatizada de falhas físicas em placas de circuito impresso. Os experimentos evidenciaram que a Transferência de Aprendizado é determinante nesse domínio: a arquitetura **`ResNet-50`** alcançou **99,76% de acurácia** e **0,9977 de Macro F1-Score** no conjunto de teste independente, superando amplamente a rede convolucional treinada do zero (`0,2663`) e demonstrando alta aplicabilidade para controle de qualidade automatizado.

---

## 6 ESTRUTURA DO REPOSITÓRIO E COMO EXECUTAR

```text
pcb-defects-classification/
├── README.md                          # Relatório técnico-acadêmico (Normas ABNT)
├── requirements.txt                   # Dependências do projeto
├── src/
│   └── train.py                       # Pipeline completo (extração, treino, métricas e Grad-CAM)
└── outputs/
    ├── best_resnet50.pth              # Pesos do melhor modelo (ResNet-50)
    ├── best_efficientnet_b0.pth       # Pesos da EfficientNet-B0
    ├── best_custom_cnn.pth            # Pesos da CustomHardwareCNN
    ├── training_curves.png            # Curvas de perda e Macro-F1 na validação
    ├── confusion_matrix_best.png      # Matriz de confusão no conjunto de teste
    ├── gradcam_explanations.png       # Mapas de atenção visual Grad-CAM
    └── metrics_report.json            # Métricas detalhadas e histórico por época
```

### Execução no Google Colab ou Ambiente Local

1. Ative a aceleração por GPU no Google Colab (**Ambiente de execução $\rightarrow$ Alterar tipo de ambiente de execução $\rightarrow$ GPU T4**).
2. Clone o repositório, instale as dependências e execute o treinamento:

```bash
git clone [https://github.com/SEU_USUARIO/pcb-defects-classification.git](https://github.com/SEU_USUARIO/pcb-defects-classification.git)
cd pcb-defects-classification
pip install -r requirements.txt
python src/train.py --epochs 15 --batch-size 32 --lr 3e-4
```

*(Caso não haja acesso à API do Kaggle no ambiente, utilize `--synthetic` para validar a execução completa do pipeline em modo de demonstração.)*

---

## REFERÊNCIAS

HE, Kaiming et al. Deep residual learning for image recognition. In: **IEEE CONFERENCE ON COMPUTER VISION AND PATTERN RECOGNITION (CVPR)**, 2016, Las Vegas. *Proceedings* [...]. Piscataway: IEEE, 2016. p. 770-778.

HUANG, Weibo; WEI, Peng. A PCB dataset for defects detection and classification. **Journal of Latex Class Files**, v. 14, n. 8, p. 1-9, 2019. Disponível em: https://www.kaggle.com/datasets/akhatova/pcb-defects. Acesso em: 7 dez. 2026.

LECUN, Yann; BENGIO, Yoshua; HINTON, Geoffrey. Deep learning. **Nature**, London, v. 521, n. 7553, p. 436-444, maio 2015.

SELVARAJU, Ramprasaath R. et al. Grad-CAM: visual explanations from deep networks via gradient-based localization. In: **IEEE INTERNATIONAL CONFERENCE ON COMPUTER VISION (ICCV)**, 2017, Venice. *Proceedings* [...]. Piscataway: IEEE, 2017. p. 618-626.

TAN, Mingxing; LE, Quoc V. EfficientNet: rethinking model scaling for convolutional neural networks. In: **INTERNATIONAL CONFERENCE ON MACHINE LEARNING (ICML)**, 36., 2019, Long Beach. *Proceedings* [...]. PMLR, 2019. p. 6105-6114.
