# Diretório de Dados (`data/`)

Estrutura reservada para artefatos de dados do sistema de controle gestual e teclado virtual:

- `gestures/`: Datasets customizados de keypoints estáticos e históricos temporais gravados pelo módulo `src.learning`, mantendo compatibilidade estrutural com os modelos base em `model/`.
- `dictionaries/`: Léxicos e listas de frequência de palavras (ex.: PT-BR / EN) utilizados pelo decodificador *swipe-to-type* em `src.keyboard`.
