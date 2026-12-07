# Literary Genre Classifier

Sistema de Processamento de Linguagem Natural (PLN) para classificação de gêneros literários e recomendação de livros a partir de obras em domínio público do [Project Gutenberg](https://www.gutenberg.org/).

**Aplicação:** https://literary-genre-classifier.onrender.com/  
**Repositório:** https://github.com/marcelliharbs/literary-genre-classifier

## Sobre o projeto

O projeto utiliza metadados e textos de **312 obras em inglês** do Project Gutenberg. O conjunto reúne informações como título, autor, assuntos, classificação da Library of Congress (LoC), sinopse e trechos dos livros.

O trabalho compara diferentes representações textuais em três tarefas: classificação de gêneros, recomendação por similaridade e visualização do acervo.

## Funcionalidades

- **Busca por tema:** encontra livros relacionados aos termos informados.
- **Recomendação por similaridade:** sugere obras com características textuais semelhantes.
- **Recomendação por perfil:** recomenda livros a partir de preferências e títulos de referência.
- **Chatbot com RAG:** interpreta pedidos em português, consulta o recomendador e explica as sugestões com base nas sinopses recuperadas.
- **Mapa 3D de gêneros:** visualiza os livros em um espaço tridimensional construído a partir de embeddings.
- **Catálogo:** permite explorar e filtrar as obras disponíveis.
- **Painel de avaliação:** apresenta métricas dos modelos e resultados das recomendações.

> No chatbot, a LLM não escolhe os livros. Ela reescreve a consulta e explica os resultados selecionados pelo recomendador.

## Tecnologias e técnicas

### Processamento de texto

O pré-processamento inclui:

- Limpeza e normalização;
- Tokenização;
- Remoção de stopwords;
- Lematização e stemming.

### Representações textuais

Foram comparadas quatro representações:

- Bag of Words (BoW);
- TF-IDF;
- Word2Vec;
- BERT, utilizando Sentence-BERT `all-MiniLM-L6-v2`.

### Modelos e métodos

- Regressão logística com pesos balanceados para classificação;
- Similaridade por cosseno para recuperação de livros;
- Reciprocal Rank Fusion (RRF) para combinar resultados;
- UMAP para redução dimensional e visualização 3D;
- DistilBERT para análise de sentimentos;
- `bert-base-NER` para reconhecimento de entidades;
- REBEL para extração de relações.

### Chatbot e RAG

O chatbot utiliza uma LLM generativa por API e um fluxo de recuperação e geração (RAG):

1. A LLM interpreta o pedido em português e o transforma em uma estrutura JSON com intenção, palavras-chave em inglês, gênero e títulos mencionados.
2. O código valida essa estrutura e utiliza a consulta no recomendador.
3. A recuperação combina BoW e TF-IDF por Reciprocal Rank Fusion.
4. A LLM explica as recomendações usando as sinopses recuperadas e cita as fontes.
5. Respostas inválidas ou sem citações verificáveis são descartadas, com retorno a respostas baseadas em regras.

O sistema também possui proteções contra prompt injection, tratando o texto enviado pelo usuário como dado.

## Resultados

### Classificação de gêneros

A classificação foi realizada com regressão logística. Foram utilizados 218 livros rotulados em 18 gêneros, divididos de forma estratificada em 163 livros para treino e 55 para teste.

| Representação | Acurácia | F1-macro |
|---|---:|---:|
| **TF-IDF** | **0,618** | **0,405** |
| BoW | 0,582 | 0,301 |
| BERT (MiniLM) | 0,473 | 0,322 |
| Word2Vec | 0,036 | 0,012 |

O TF-IDF apresentou o melhor desempenho nas duas métricas. A diferença entre acurácia e F1-macro indica maior dificuldade em classificar gêneros com poucos exemplos.

### Busca e recomendação

A recomendação foi avaliada utilizando livros rotulados como consultas. As métricas foram Precision@3, Precision@5 e Mean Reciprocal Rank (MRR), considerando como acerto a recomendação de livros do mesmo gênero da obra de referência.

| Modelo | P@3 | P@5 | MRR |
|---|---:|---:|---:|
| BoW | 0,382 | 0,325 | 0,543 |
| TF-IDF | 0,375 | 0,352 | 0,541 |
| Word2Vec | 0,255 | 0,238 | 0,396 |
| BERT | 0,408 | 0,369 | 0,556 |
| **TF-IDF + BERT (RRF)** | **0,442** | **0,400** | **0,598** |
| BoW + TF-IDF + Word2Vec + BERT (RRF) | 0,416 | 0,382 | 0,587 |
| Acaso (baseline) | 0,111 | 0,111 | — |

A combinação **TF-IDF + BERT por RRF** obteve o melhor resultado. As representações se complementam: o TF-IDF identifica termos específicos, enquanto o BERT aproxima livros com enredos semanticamente semelhantes.

### Visualização do acervo

O mapa 3D utiliza embeddings MiniLM das sinopses, reduzidos com UMAP e coloridos de acordo com o gênero. Há regiões com concentração de determinados gêneros, mas também existe sobreposição entre eles, indicando que os gêneros não se separam perfeitamente apenas pelo texto das sinopses.

## Chatbot com RAG

O chatbot permite que o usuário descreva em português o tipo de livro que procura. Com uma LLM configurada, o sistema:

- Reescreve o pedido em palavras-chave em inglês, gênero e títulos citados;
- Recupera livros por meio do recomendador;
- Explica por que cada obra combina com o pedido, citando as sinopses utilizadas.

A LLM não seleciona os livros: essa etapa permanece sob responsabilidade do recomendador. O comportamento foi verificado por **28 testes automatizados**, incluindo cenários de indisponibilidade da LLM, respostas malformadas, livros fora do acervo e tentativas de prompt injection.

## Configuração da chave de API

Para utilizar o chatbot com LLM, é necessário informar uma chave de API. O código aceita provedores:

- Anthropic (Claude);
- OpenAI (GPT);
- Google (Gemini).

Sem uma chave configurada, o chatbot mantém uma alternativa baseada em regras. A busca e a recomendação não dependem de uma API de LLM.

> Não compartilhe sua chave de API publicamente. Configure-a como variável de ambiente ou segredo no ambiente de hospedagem, conforme a configuração da aplicação.

## Limitações

- **Amostra pequena:** o acervo possui 312 livros, dos quais 94 não têm gênero informado.
- **Rótulos simplificados:** os gêneros foram inferidos por regras aplicadas aos assuntos do Gutenberg, e cada livro recebe apenas um gênero.
- **Sinopses curtas:** a busca, a recomendação e o RAG dependem de sinopses com extensão e qualidade variáveis.
- **Dependência de API no chatbot:** o uso de uma LLM remota exige chave de API e está sujeito a latência e custos. Sem ela, o chatbot funciona por regras.
- **Técnicas experimentais:** análise de sentimentos, reconhecimento de entidades e extração de relações foram explorados, mas não integrados à aplicação.

## Próximos passos

- Ativar o recomendador híbrido TF-IDF + BERT na aplicação e testar um reranker.
- Ampliar o acervo e permitir múltiplos gêneros por livro, revisando os rótulos.
- Integrar o classificador à aplicação para sugerir gêneros a livros sem rótulo.
- Avaliar o fine-tuning de um transformer para classificação.
- Indexar trechos maiores dos livros.
- Testar uma LLM local para reduzir a dependência de chaves de API pagas.

## Equipe

- João Eduardo Cappellari Trevisol
- Marcelli Rita Harbs
- Matheus Ohrt Perazzo Leite Galvão

## Uso de inteligência artificial

Foram utilizadas ferramentas de IA generativa durante o desenvolvimento, incluindo apoio à implementação, depuração, análise de resultados e elaboração da documentação.

---

**Palavras-chave:** Processamento de Linguagem Natural (PLN), Sistemas de Recomendação, Embeddings Semânticos, RAG.
